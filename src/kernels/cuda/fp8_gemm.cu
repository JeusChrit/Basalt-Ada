// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#include <atomic>
#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}

#if BASALT_CUDA_CC >= 120
template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}
#else
constexpr int kAdaBr = 128, kAdaBk = 64, kAdaSt = 3;
constexpr int kAdaWt = 2, kAdaWr = 4, kAdaNt = kAdaWt * kAdaWr * 32;
constexpr int kAdaWrow = kAdaBr / kAdaWr, kAdaMr = kAdaWrow / 8;

enum class AdaFp8Mode { F32, BF16, SharedDown, SwiGlu };

struct AdaFp8Args {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* w;
    const std::uint16_t* w_scales;
    void* y;
    const float* beta;
    const float* routed;
    int rows, k, tokens, tok_tiles, row_tiles;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ada_mma_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ int ada_sw64(int row, int byte) { return (row << 6) + (byte ^ (((row >> 1) & 3) << 4)); }

template <AdaFp8Mode Mode, int BT>
__global__ void __launch_bounds__(kAdaNt, 2) fp8_a8_gemm_ada_kernel(const __grid_constant__ AdaFp8Args p) {
    constexpr int WTOK = BT / kAdaWt;
    constexpr int MT = WTOK / 16;
    constexpr int ACT_STAGE = BT * kAdaBk;
    constexpr int W_STAGE = kAdaBr * kAdaBk;
    constexpr int ACT_BYTES = kAdaSt * ACT_STAGE;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + ACT_BYTES;

    const int b = (int) blockIdx.x;
    int tt, rt;
    if (p.row_tiles <= 4) {
        // RowFast (e.g. hc_down [256 x 8192]): pair row tiles of the same token block so x hits L2.
        rt = b % p.row_tiles;
        tt = b / p.row_tiles;
    } else {
        const int grp = min(4, p.tok_tiles);
        const int first = (b / (grp * p.row_tiles)) * grp;
        const int gsz = min(grp, p.tok_tiles - first);
        const int in = b - first * p.row_tiles;
        rt = in / gsz;
        tt = first + in % gsz;
    }

    const int half = p.rows / 2;
    const int out_row0 = rt * (Mode == AdaFp8Mode::SwiGlu ? (kAdaBr / 2) : kAdaBr);
    const int tok0 = tt * BT;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k >> 6;

    const int c_off = (tid & 3) << 4;
    const int r0 = tid >> 2;
    const int r1 = r0 + 64;
    const bool a_ok0 = (tok0 + r0) < p.tokens;
    const bool a_ok1 = (BT == 128) && ((tok0 + r1) < p.tokens);
    const int soff0 = ada_sw64(r0, c_off);
    const int soff1 = ada_sw64(r1, c_off);

    int wr0, wr1;
    bool w_ok0, w_ok1;
    if constexpr (Mode == AdaFp8Mode::SwiGlu) {
        wr0 = out_row0 + r0;
        wr1 = half + out_row0 + r0;
        w_ok0 = wr0 < half;
        w_ok1 = w_ok0;
    } else {
        wr0 = out_row0 + r0;
        wr1 = out_row0 + r1;
        w_ok0 = wr0 < p.rows;
        w_ok1 = wr1 < p.rows;
    }

    const std::uint8_t* const gA0 = p.x + (std::int64_t) (a_ok0 ? (tok0 + r0) : 0) * p.k + c_off;
    const std::uint8_t* const gA1 = p.x + (std::int64_t) (a_ok1 ? (tok0 + r1) : 0) * p.k + c_off;
    const std::uint8_t* const gW0 = p.w + (std::int64_t) (w_ok0 ? wr0 : 0) * p.k + c_off;
    const std::uint8_t* const gW1 = p.w + (std::int64_t) (w_ok1 ? wr1 : 0) * p.k + c_off;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * ACT_STAGE;
        unsigned char* const ws = w_s + st * W_STAGE;
        const int k0 = kt << 6;
        ada_cp16z(as + soff0, gA0 + k0, a_ok0 ? 16 : 0);
        if constexpr (BT == 128) ada_cp16z(as + soff1, gA1 + k0, a_ok1 ? 16 : 0);
        ada_cp16z(ws + soff0, gW0 + k0, w_ok0 ? 16 : 0);
        ada_cp16z(ws + soff1, gW1 + k0, w_ok1 ? 16 : 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[MT][kAdaMr][4] = {};
    const int a_row = lane & 15, a_col = (lane >> 4) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;

    if (k_tiles > 0) issue_stage(0, 0);
    if (k_tiles > 1) issue_stage(1, 1);

    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else                  asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (kt + 2 < k_tiles) issue_stage(kt + 2, (kt + 2) % kAdaSt);

        const int st = kt % kAdaSt;
        const unsigned char* const as = act_s + st * ACT_STAGE;
        const unsigned char* const ws = w_s + st * W_STAGE;

        unsigned a[2][MT][4], b_frag[2][kAdaMr][2];
        auto load_k = [&](int ks, unsigned (&af)[MT][4], unsigned (&bf)[kAdaMr][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ada_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          ada_su(as + ada_sw64(wtk * WTOK + mt * 16 + a_row, (ks << 5) + a_col)));
            if constexpr (Mode == AdaFp8Mode::SwiGlu) {
                ada_ldsm4(bf[0][0], bf[0][1], bf[1][0], bf[1][1],
                          ada_su(ws + ada_sw64(wrw * 16 + b_row, (ks << 5) + b_col)));
                ada_ldsm4(bf[2][0], bf[2][1], bf[3][0], bf[3][1],
                          ada_su(ws + ada_sw64(64 + wrw * 16 + b_row, (ks << 5) + b_col)));
            } else {
#pragma unroll
                for (int mr = 0; mr < kAdaMr; mr += 2)
                    ada_ldsm4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1],
                              ada_su(ws + ada_sw64(wrw * kAdaWrow + mr * 8 + b_row, (ks << 5) + b_col)));
            }
        };

        load_k(0, a[0], b_frag[0]);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks == 0) load_k(1, a[1], b_frag[1]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    ada_mma_e4m3(acc[mt][mr][0], acc[mt][mr][1], acc[mt][mr][2], acc[mt][mr][3],
                                 a[ks][mt][0], a[ks][mt][1], a[ks][mt][2], a[ks][mt][3],
                                 b_frag[ks][mr][0], b_frag[ks][mr][1]);
        }
    }

    const int g = lane >> 2, c2 = (lane & 3) << 1;
    if constexpr (Mode == AdaFp8Mode::SwiGlu) {
        float2 gs_r[2], us_r[2];
#pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            const int r = out_row0 + wrw * 16 + mr * 8 + c2;
            if (r < half) {
                gs_r[mr] = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + r)));
                us_r[mr] = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + half + r)));
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                if (tk >= p.tokens) continue;
                const float as = __ldg(p.x_scales + tk);
                __nv_bfloat16* brow = static_cast<__nv_bfloat16*>(p.y) + (std::int64_t) tk * half;
#pragma unroll
                for (int mr = 0; mr < 2; ++mr) {
                    const int r = out_row0 + wrw * 16 + mr * 8 + c2;
                    if (r >= half) continue;
                    const float g0 = __fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), gs_r[mr].x);
                    const float g1 = __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), gs_r[mr].y);
                    const float u0 = __fmul_rn(__fmul_rn(acc[mt][mr + 2][2 * h], as), us_r[mr].x);
                    const float u1 = __fmul_rn(__fmul_rn(acc[mt][mr + 2][2 * h + 1], as), us_r[mr].y);
                    const float o0 = (g0 / (1.0f + __expf(-g0))) * u0;
                    const float o1 = (g1 / (1.0f + __expf(-g1))) * u1;
                    *reinterpret_cast<__nv_bfloat162*>(brow + r) = __floats2bfloat162_rn(o0, o1);
                }
            }
    } else {
        float2 ws_r[kAdaMr];
#pragma unroll
        for (int mr = 0; mr < kAdaMr; ++mr) {
            const int r = out_row0 + wrw * kAdaWrow + mr * 8 + c2;
            ws_r[mr] = r < p.rows ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(p.w_scales + r)))
                                  : make_float2(0.0f, 0.0f);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                if (tk >= p.tokens) continue;
                const float as = __ldg(p.x_scales + tk);
                float* orow = static_cast<float*>(p.y) + (std::int64_t) tk * p.rows;
                __nv_bfloat16* brow = static_cast<__nv_bfloat16*>(p.y) + (std::int64_t) tk * p.rows;
                const float bt = Mode == AdaFp8Mode::SharedDown ? __ldg(p.beta + tk) : 0.0f;
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr) {
                    const int r = out_row0 + wrw * kAdaWrow + mr * 8 + c2;
                    if (r >= p.rows) continue;
                    const float2 v = make_float2(__fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), ws_r[mr].x),
                                                 __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), ws_r[mr].y));
                    if constexpr (Mode == AdaFp8Mode::BF16) {
                        *reinterpret_cast<__nv_bfloat162*>(brow + r) = __floats2bfloat162_rn(v.x, v.y);
                    } else if constexpr (Mode == AdaFp8Mode::SharedDown) {
                        const float2 base = p.routed
                                                ? *reinterpret_cast<const float2*>(p.routed + (std::int64_t) tk * p.rows + r)
                                                : make_float2(0.0f, 0.0f);
                        *reinterpret_cast<float2*>(orow + r) = make_float2(fmaf(bt, v.x, base.x), fmaf(bt, v.y, base.y));
                    } else {
                        *reinterpret_cast<float2*>(orow + r) = v;
                    }
                }
            }
    }
}

template <AdaFp8Mode Mode>
void launch_ada_gemm(const Fp8A8Gemm& g, void* y, cudaStream_t s, const float* beta = nullptr,
                     const float* routed = nullptr) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    constexpr int kSmem128 = kAdaSt * (128 + kAdaBr) * kAdaBk;
    constexpr int kSmem64 = kAdaSt * (64 + kAdaBr) * kAdaBk;
    if (dev >= 0 && dev < 64 && !raised[dev].load(std::memory_order_acquire)) {
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_gemm_ada_kernel<Mode, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem128));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_gemm_ada_kernel<Mode, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_gemm_ada_kernel<Mode, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem64));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_gemm_ada_kernel<Mode, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        raised[dev].store(true, std::memory_order_release);
    }
    const int row_tiles = Mode == AdaFp8Mode::SwiGlu ? ((g.rows / 2 + kAdaBr / 2 - 1) / (kAdaBr / 2))
                                                     : ((g.rows + kAdaBr - 1) / kAdaBr);
    const bool use128 = (g.tokens >= 128) && (((g.tokens + 127) / 128) * row_tiles >= 256);
    const int bt = use128 ? 128 : 64;
    const int tok_tiles = (g.tokens + bt - 1) / bt;
    const AdaFp8Args args{g.x, g.x_scales, g.w, g.w_scales, y, beta, routed, g.rows, g.k, g.tokens, tok_tiles, row_tiles};
    if (use128)
        fp8_a8_gemm_ada_kernel<Mode, 128><<<tok_tiles * row_tiles, kAdaNt, kSmem128, s>>>(args);
    else
        fp8_a8_gemm_ada_kernel<Mode, 64><<<tok_tiles * row_tiles, kAdaNt, kSmem64, s>>>(args);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}
#endif  // BASALT_CUDA_CC >= 120
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
#if BASALT_CUDA_CC >= 120
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
#else
    launch_ada_gemm<AdaFp8Mode::BF16>(g, y, (cudaStream_t) stream);
#endif
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
#if BASALT_CUDA_CC >= 120
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
#else
    launch_ada_gemm<AdaFp8Mode::F32>(g, y, (cudaStream_t) stream);
#endif
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
#if BASALT_CUDA_CC >= 120
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
#else
    launch_ada_gemm<AdaFp8Mode::SwiGlu>(g, y, (cudaStream_t) stream_);
#endif
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
#if BASALT_CUDA_CC >= 120
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
#else
    launch_ada_gemm<AdaFp8Mode::SharedDown>(g, y, (cudaStream_t) stream_, beta, routed);
#endif
}

}  // namespace basalt::kernels

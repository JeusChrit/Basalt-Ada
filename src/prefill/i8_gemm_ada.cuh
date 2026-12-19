// src/prefill/i8_gemm_ada.cuh - Ada (sm_89) segmented INT8 m16n8k32 GEMM for prefill/i8_gemm.cu.
#pragma once

namespace basalt::prefill::i8 {
namespace {

constexpr int kAdaBr = 128, kAdaBk = 64, kAdaSt = 3;
constexpr int kAdaWt = 2, kAdaWr = 4, kAdaNt = kAdaWt * kAdaWr * 32;
constexpr int kAdaWrow = kAdaBr / kAdaWr, kAdaMr = kAdaWrow / 8;

struct AdaSeg {
    const int8_t* w;
    const float* scale;
    void* dst;
    int64_t ld;
    int rows, tile0, wide;
};
struct AdaArgs {
    const int8_t* act;
    const float* a_scale;
    AdaSeg seg[kMaxSegments];
    int nseg, ntok, k_cols, tok_tiles, row_tiles, group, epi;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
// Bank-conflict-free 64-byte row swizzle: 8 consecutive rows span all 32 shared banks cleanly.
__device__ __forceinline__ int ada_sw64(int row, int byte) { return (row << 6) + (byte ^ (((row >> 1) & 3) << 4)); }
__device__ __forceinline__ int ada_sw128(int row, int byte) { return (row << 7) + (byte ^ ((row & 7) << 4)); }

template <int BT>
__global__ void __launch_bounds__(kAdaNt, 2) gemm_ada_kernel(const __grid_constant__ AdaArgs p) {
    constexpr int WTOK = BT / kAdaWt;
    constexpr int MT = WTOK / 16;
    constexpr int ACT_STAGE = BT * kAdaBk;
    constexpr int W_STAGE = kAdaBr * kAdaBk;
    constexpr int ACT_BYTES = kAdaSt * ACT_STAGE;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + ACT_BYTES;

    // 2D L2-friendly CTA rasterization: p.group token tiles swept across row tiles.
    const int b = (int) blockIdx.x;
    const int grp = p.group;
    const int first = (b / (grp * p.row_tiles)) * grp;
    const int gsz = min(grp, p.tok_tiles - first);
    const int in = b - first * p.row_tiles;
    const int rt = in / gsz;
    const int tt = first + in % gsz;

    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const AdaSeg& s = p.seg[si];
    const int row0 = (rt - s.tile0) * kAdaBr, tok0 = tt * BT;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k_cols >> 6;

    // Precompute cp.async row/column addresses once outside the K loop.
    const int c_off = (tid & 3) << 4;
    const int r0 = tid >> 2;
    const int r1 = r0 + 64;
    const bool a_ok0 = (tok0 + r0) < p.ntok;
    const bool a_ok1 = (BT == 128) && ((tok0 + r1) < p.ntok);
    const int a_soff0 = ada_sw64(r0, c_off);
    const int a_soff1 = ada_sw64(r1, c_off);
    const int w_soff0 = a_soff0;
    const int w_soff1 = a_soff1;
    const int8_t* const gA0 = p.act + (int64_t) (a_ok0 ? (tok0 + r0) : 0) * p.k_cols + c_off;
    const int8_t* const gA1 = p.act + (int64_t) (a_ok1 ? (tok0 + r1) : 0) * p.k_cols + c_off;
    const int8_t* const gW0 = s.w + (int64_t) (row0 + r0) * p.k_cols + c_off;
    const int8_t* const gW1 = s.w + (int64_t) (row0 + r1) * p.k_cols + c_off;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * ACT_STAGE;
        unsigned char* const ws = w_s + st * W_STAGE;
        const int k0 = kt << 6;
        ada_cp16z(as + a_soff0, gA0 + k0, a_ok0 ? 16 : 0);
        if constexpr (BT == 128) ada_cp16z(as + a_soff1, gA1 + k0, a_ok1 ? 16 : 0);
        ada_cp16z(ws + w_soff0, gW0 + k0, 16);
        ada_cp16z(ws + w_soff1, gW1 + k0, 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int acc[MT][kAdaMr][4] = {};
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;

    // 3-stage pipeline: prefetch stages 0 & 1, single __syncthreads() per K step, zero WAR hazard.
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
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      ada_su(as + ada_sw64(wtk * WTOK + mt * 16 + a_row, (ks << 5) + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; mr += 2)
                ldsm4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1],
                      ada_su(ws + ada_sw64(wrw * kAdaWrow + mr * 8 + b_row, (ks << 5) + b_col)));
        };

        load_k(0, a[0], b_frag[0]);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks == 0) load_k(1, a[1], b_frag[1]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    mma_s8(acc[mt][mr], a[ks][mt][0], a[ks][mt][1], a[ks][mt][2], a[ks][mt][3],
                           b_frag[ks][mr][0], b_frag[ks][mr][1]);
        }
    }

    // Hoist per-row weight scales once (reused across all MT * 2 token rows).
    const int g = lane >> 2, q = lane & 3, c2 = q << 1;
    const int rw = row0 + wrw * kAdaWrow;
    float2 sw[kAdaMr];
#pragma unroll
    for (int mr = 0; mr < kAdaMr; ++mr)
        sw[mr] = __ldg(reinterpret_cast<const float2*>(s.scale + rw + mr * 8 + c2));

    const bool bf = p.epi == (int) Epilogue::StoreBF16;
    const bool wide = s.wide != 0;

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
            if (wide) {
                const float sa = tk < p.ntok ? __ldg(p.a_scale + tk) : 0.0f;
                float2 v[kAdaMr];
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    v[mr] = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw[mr].x),
                                        i8_value(acc[mt][mr][2 * h + 1], sa, sw[mr].y));
                if (bf) {
                    unsigned w4[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[i].x, v[i].y);
                        w4[i] = *reinterpret_cast<const unsigned*>(&b2);
                    }
                    quad_transpose(w4, q);
                    if (tk < p.ntok)
                        *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(s.dst) + (int64_t) tk * s.ld + rw + q * 8) =
                            make_uint4(w4[0], w4[1], w4[2], w4[3]);
                } else {
#pragma unroll
                    for (int j = 0; j < kAdaMr; j += 2) {
                        const bool odd = (q & 1) != 0;
                        const float2 v0 = v[j], v1 = v[j + 1], send = odd ? v0 : v1;
                        const float2 got = make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1),
                                                       __shfl_xor_sync(0xffffffffu, send.y, 1));
                        const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                        const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                        if (tk < p.ntok)
                            *reinterpret_cast<float4*>(static_cast<float*>(s.dst) + (int64_t) tk * s.ld + r) = o;
                    }
                }
                continue;
            }
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int r = rw + mr * 8 + c2;
                const float2 v = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw[mr].x),
                                             i8_value(acc[mt][mr][2 * h + 1], sa, sw[mr].y));
                i8_store2(s.dst, s.ld, tk, r, v, p.epi);
            }
        }
}

// Bit-plane head fallback (Planes = true): preserves exact 128-K in-place decode contract.
__global__ void __launch_bounds__(kAdaNt) gemm_ada_planes_kernel(const __grid_constant__ AdaArgs p) {
    constexpr int kBt = 64, kBk = 128, kSt = 2;
    constexpr int kWtok = kBt / kAdaWt, kMt = kWtok / 16;
    constexpr int kActBytes = kSt * kBt * kBk;
    constexpr int kWBytes = kSt * kAdaBr * kBk;
    __shared__ __align__(128) unsigned char smem[kActBytes + kWBytes];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + kActBytes;

    const int b = (int) blockIdx.x;
    const int tt = b % p.tok_tiles, rt = b / p.tok_tiles;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const AdaSeg& s = p.seg[si];
    const int row0 = (rt - s.tile0) * kAdaBr, tok0 = tt * kBt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k_cols / kBk;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        const int k0 = kt * kBk;
        constexpr int ROW_CHUNKS = kBk / 16;
        constexpr int A_CHUNKS = (kBt * kBk) / 16;
        for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.ntok;
            ada_cp16z(as + ada_sw128(r, c), ok ? (p.act + (int64_t) tk * p.k_cols + k0 + c) : p.act, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBr * kBk) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int wr = row0 + r;
            ada_cp16z(ws + ada_sw128(r, c), s.w + (int64_t) wr * p.k_cols + k0 + c, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int acc[kMt][kAdaMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    if (k_tiles > 0) issue_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int st = kt & 1;
        const unsigned char* const as = act_s + st * kBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        for (int it = tid; it < kAdaBr * 4; it += kAdaNt) {
            const int row = it >> 2, j = it & 3;
            basalt::kernels::i8p::Block blk;
            blk.nib = *reinterpret_cast<const uint4*>(ws + ada_sw128(row, 16 * j));
            blk.top = *reinterpret_cast<const uint2*>(ws + ada_sw128(row, 64 + 8 * j));
            blk.low = *reinterpret_cast<const uint2*>(ws + ada_sw128(row, 96 + 8 * j));
            uint32_t q[8];
            basalt::kernels::i8p::codes(blk, q);
            __syncwarp();
            *reinterpret_cast<uint4*>(ws + ada_sw128(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(ws + ada_sw128(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kBk / 32; ++ks) {
            unsigned a[kMt][4], b_frag[kAdaMr][2];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      ada_su(as + ada_sw128(wtk * kWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr)
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1],
                          ada_su(ws + ada_sw128(wrw * kAdaWrow + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    mma_s8(acc[mt][mr], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int r = row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3);
                const float2 sw2 = __ldg(reinterpret_cast<const float2*>(s.scale + r));
                const float2 v = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw2.x),
                                             i8_value(acc[mt][mr][2 * h + 1], sa, sw2.y));
                i8_store2(s.dst, s.ld, tk, r, v, p.epi);
            }
        }
}

inline int ada_pick_bt(const Segment* seg, int nseg, int64_t tokens) {
    if (seg[0].planes || tokens < 128) return 64;
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) tiles += (int) (seg[i].rows / kAdaBr);
    return ((tokens + 127) / 128) * tiles >= 128 ? 128 : 64;
}

inline void ada_ensure_smem(int dev) {
    static std::atomic<bool> raised[64];
    if (dev < 0 || dev >= 64 || raised[dev].load(std::memory_order_acquire)) return;
    constexpr int kSmem128 = kAdaSt * (128 + kAdaBr) * kAdaBk;
    constexpr int kSmem64 = kAdaSt * (64 + kAdaBr) * kAdaBk;
    cudaFuncSetAttribute(gemm_ada_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem128);
    cudaFuncSetAttribute(gemm_ada_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemm_ada_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem64);
    cudaFuncSetAttribute(gemm_ada_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    ck("smem");
    raised[dev].store(true, std::memory_order_release);
}

inline int ada_raster_group(int tok_tiles) {
    static const int cfg = []() {
        const char* e = std::getenv("BASALT_I8_RASTER");
        if (e && *e) {
            const int v = std::atoi(e);
            return v > 0 ? v : -1;
        }
        return 4;
    }();
    return (cfg < 0 || cfg > tok_tiles) ? tok_tiles : cfg;
}

}  // namespace

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue, size_t) {
    if (tokens <= kGemvMaxT) return {};
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    return {ada_pick_bt(seg, nseg, tokens), kAdaBr, 1, 0, false, 0};
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
    const bool planes = seg[0].planes;
    for (int i = 1; i < nseg; ++i)
        if (seg[i].planes != planes) {
            basalt::log::error("basalt", "i8 gemm: mixed bit-plane and dense segments are unsupported on Ada");
            std::exit(1);
        }
    if (planes && w_cols % 128 != 0) {
        basalt::log::error("basalt", "i8 gemm: bit-plane columns (%lld) must be a multiple of 128", (long long) w_cols);
        std::exit(1);
    }
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const int bt = ada_pick_bt(seg, nseg, tokens);
    const int64_t esz = epi == Epilogue::StoreBF16 ? 2 : 4;
    AdaArgs p{};
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        const int wide = (epi != Epilogue::Add && ((uintptr_t) s.dst & 15) == 0 && (s.ld_dst * esz) % 16 == 0) ? 1 : 0;
        p.seg[i] = {static_cast<const int8_t*>(s.w),
                    s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, tiles, wide};
        tiles += (int) (s.rows / kAdaBr);
    }
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.k_cols = (int) w_cols;
    p.tok_tiles = (int) ((tokens + bt - 1) / bt);
    p.row_tiles = tiles;
    p.group = ada_raster_group(p.tok_tiles);
    p.epi = (int) epi;

    const cudaStream_t st = (cudaStream_t) stream;
    if (planes) {
        gemm_ada_planes_kernel<<<(unsigned) (p.tok_tiles * tiles), kAdaNt, 0, st>>>(p);
    } else {
        int dev = 0;
        cudaGetDevice(&dev);
        ada_ensure_smem(dev);
        if (bt == 128) {
            constexpr int kSmem128 = kAdaSt * (128 + kAdaBr) * kAdaBk;
            gemm_ada_kernel<128><<<(unsigned) (p.tok_tiles * tiles), kAdaNt, kSmem128, st>>>(p);
        } else {
            constexpr int kSmem64 = kAdaSt * (64 + kAdaBr) * kAdaBk;
            gemm_ada_kernel<64><<<(unsigned) (p.tok_tiles * tiles), kAdaNt, kSmem64, st>>>(p);
        }
    }
    ck("gemm");
}

}  // namespace basalt::prefill::i8

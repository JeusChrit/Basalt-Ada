// src/prefill/moe_fp4_ada.cuh - Ada (sm_89) NVFP4 MoE prefill fallback.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {
// Ada Lovelace (sm_89): native mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 over in-place NVFP4 blobs.
// Activations are stored row-major as FP16 (no FP4 double-term quantization); weights unpack E2M1 * UE4M3 directly
// into FP16 pairs per 16-value sub-block in registers, matching NVFP4 precision with full FP32 accumulation.
constexpr int kAdaBT = 128;          // 2 x kTileTokens (matches plan_blocks_kernel / max_blocks)
constexpr int kAdaBR = 128;          // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kAdaBK = 64;           // 64 K per stage (1 NVFP4 block = 36 B = 4 x k16 MMA steps)
constexpr int kAdaThreads = 256;
constexpr int kAdaNS = 2;
constexpr int kAdaAStride = kAdaBK * 2;                   // 128 B
constexpr int kAdaAStage = kAdaBT * kAdaAStride;          // 16384 B
constexpr int kAdaBBlockBytes = 36;                       // 4 E4M3 scales + 32 B E2M1 codes per 64 K
constexpr int kAdaBRowStride = 64;                        // covers up to 12 B align pad + 36 B = 48 B
constexpr int kAdaBStage = kAdaBR * kAdaBRowStride;       // 8192 B
constexpr int kAdaSmem = kAdaNS * (kAdaAStage + kAdaBStage);  // 49152 B

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e2m1_f16_bits(uint32_t q) {
    const uint32_t s = (q & 8u) << 12;
    const uint32_t m = q & 7u;
    const uint32_t mag = (m == 0u) ? 0u : (m == 1u ? 0x3800u : (0x3800u + (m << 9)));
    return s | mag;
}

__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ int swa_ada(int rr, int lb) { return rr * kAdaAStride + (lb ^ ((rr & 7) << 4)); }

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off) {
    __shared__ int32_t ts[1024], bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kAdaBT - 1) / kAdaBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
    }
}

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

__global__ void f32_to_f16_rows_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                       int64_t rows, int cols, int64_t ld, uint16_t* __restrict__ out,
                                       float* __restrict__ gs) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int n4 = cols >> 2;
    const int64_t sr = ids ? ids[r] : r;
    const float4* src = reinterpret_cast<const float4*>(x + sr * ld);
    uint2* dst = reinterpret_cast<uint2*>(out + r * cols);

    float amax = 0.0f;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        const float4 v = src[c4];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float smax[8];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float w = lane < 8 ? smax[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) smax[0] = w;
    }
    __syncthreads();
    const float row_amax = smax[0];
    const bool extreme = gs != nullptr && (row_amax > 1024.0f || (row_amax > 0.0f && row_amax < 1e-3f));
    const float g = extreme ? row_amax : 1.0f;
    if (tid == 0 && gs) gs[r] = g;
    const float raw_inv = extreme ? 1.0f / g : 1.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        const float4 v = src[c4];
        const __half2 h0 = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
        const __half2 h1 = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
        dst[c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__global__ void fill_ones_kernel(float* __restrict__ gs, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gs[i] = 1.0f;
}

struct AdaGemmArgs {
    const uint8_t* blob[kMaxBatch];
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off, tail_off;
    const uint16_t* a16;
    const float* gs;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    int n, w_cols, half;
    float cg, cu, swiglu_limit;
    bool gelu;
};

template <bool SWIGLU>
__device__ __forceinline__ int ada_b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kAdaBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int ada_b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

__device__ __forceinline__ float ada_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ada_fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float ada_gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
__device__ __forceinline__ float ada_swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    g *= s.x;
    u *= s.y;
    const float tg = cg > 0.0f ? cg * ada_fast_tanh(g * inv_cg) : g;
    const float tu = cu > 0.0f ? cu * ada_fast_tanh(u * inv_cu) : u;
    const float sig = ada_fast_sigmoid(g);
    return __fmul_rn(__fmul_rn(tg, sig), tu) * s.z;
}
__device__ __forceinline__ float ada_swiglu_clamped(float g, float u, float4 s, float limit) {
    g *= s.x;
    u *= s.y;
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
}
__device__ __forceinline__ float ada_swiglu_plain(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

__global__ void ada_tails_kernel(AdaGemmArgs a, size_t tail_off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) *(float4*) (dst + 4 * j) = *(const float4*) (a.blob[j] + tail_off);
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void ada_load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                               int brow0, int cnt, int first, const uint16_t* a16, int w_cols,
                                               const uint8_t* w_src, size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAdaAStage;
    uint8_t* bs = smem + kAdaNS * kAdaAStage + stage * kAdaBStage;
    const int n_rows = ntiles * kTileTokens;
    // A: 64 FP16 elements per row = 128 B = 8 x 16 B chunks
    for (int i = threadIdx.x; i < n_rows * 8; i += kAdaThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa_ada(r, q << 4), a16 + (size_t) src_row * (size_t) w_cols + (size_t) kt * kAdaBK + (q << 3));
    }
    // B: 128 weight rows x 36 B block (aligned 16B copy of 3 x 16 = 48 B covers any 4-byte offset)
    for (int i = threadIdx.x; i < kAdaBR * 3; i += kAdaThreads) {
        const int row = i / 3, part = i - row * 3;
        const uint8_t* src = w_src + (size_t) ada_b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kAdaBBlockBytes;
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * kAdaBRowStride + part * 16, src_al + part * 16);
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kAdaThreads, 2) void ada_gemm_kernel(const AdaGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kAdaBT];

    int j, tp;
    if (a.blk_off) {
        const int y = a.blk_off[0] + (int) blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    } else {
        j = blockIdx.z;
        tp = blockIdx.y;
    }
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * kAdaBT;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols / kAdaBK;
    const size_t row_bytes = (size_t) nkt * kAdaBBlockBytes;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j]
                        : a.base  ? a.base + (size_t) j * a.stride
                                  : a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = ada_b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) ada_b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        ada_load_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a16, a.w_cols,
                                       w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            ada_load_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a16,
                                           a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAdaAStage;
            const uint8_t* bs = smem + kAdaNS * kAdaAStage + st * kAdaBStage;

            const uint8_t* bp[4];
            const unsigned kt_pad = (unsigned) (kt * kAdaBBlockBytes);
            uint32_t s2[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = ada_b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                const uint8_t* blk = bs + sr * kAdaBRowStride + pad;
                bp[r] = blk + 4;
                const uint32_t sc = *reinterpret_cast<const uint32_t*>(blk);
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) s2[r][sb] = ue4m3_f16x2((sc >> (sb * 8)) & 0xFFu);
            }

            auto step = [&](int sb) {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + swa_ada(warp_m * 64 + mt * 16 + a_row, sb * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint16_t raw = *reinterpret_cast<const uint16_t*>(bp[r] + sb * 8 + tig * 2);
                    const uint32_t w_lo = e2m1_f16_bits(raw & 0xFu) | (e2m1_f16_bits((raw >> 8) & 0xFu) << 16);
                    const uint32_t w_hi = e2m1_f16_bits((raw >> 4) & 0xFu) | (e2m1_f16_bits((raw >> 12) & 0xFu) << 16);
                    const uint32_t b0 = hmul2_u(w_lo, s2[r][sb]);
                    const uint32_t b1 = hmul2_u(w_hi, s2[r][sb]);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma16816(acc[mt][r], af[mt], b0, b1);
                }
            };
            step(0);
            step(1);
            step(2);
            step(3);
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
        const bool sc = a.cg > 0.0f || a.cu > 0.0f;
        const float inv_cg = a.cg > 0.0f ? 1.0f / a.cg : 0.0f, inv_cu = a.cu > 0.0f ? 1.0f / a.cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h] * gscale, g1 = acc[mt][r][2 * h + 1] * gscale;
                    const float u0 = acc[mt][r + 2][2 * h] * gscale, u1 = acc[mt][r + 2][2 * h + 1] * gscale;
                    float v0, v1;
                    if (a.gelu) {
                        v0 = ada_gelu_gate(g0, u0, tail);
                        v1 = ada_gelu_gate(g1, u1, tail);
                    } else if (a.swiglu_limit > 0.0f) {
                        v0 = ada_swiglu_clamped(g0, u0, tail, a.swiglu_limit);
                        v1 = ada_swiglu_clamped(g1, u1, tail, a.swiglu_limit);
                    } else if (sc) {
                        v0 = ada_swiglu_cap(g0, u0, tail, a.cg, a.cu, inv_cg, inv_cu);
                        v1 = ada_swiglu_cap(g1, u1, tail, a.cg, a.cu, inv_cg, inv_cu);
                    } else {
                        v0 = ada_swiglu_plain(g0, u0, tail);
                        v1 = ada_swiglu_plain(g1, u1, tail);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kAdaBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h] * gscale, v1 = acc[mt][r][2 * h + 1] * gscale;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}


// ============================================================================
// Ada W4A8 k=64 Fused-SwiGLU IMMA.16832.S8.S8 (NVFP4 & rotated NVINT4)
// Env flags: BASALT_ADA_W4A8=1, BASALT_ADA_NVINT4_ROT=1
// ============================================================================
inline bool ada_use_w4a8() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_W4A8");
        return !(e && e[0] == '0');
    }();
    return v;
}
inline bool ada_use_nvint4_rot() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_NVINT4_ROT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}
inline bool ada_use_lm31_rot() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_LM31_ROT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

inline bool ada_use_imma_u4_g64() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_IMMA_U4_G64");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}
inline bool ada_imma_two_gu() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_IMMA_TWO_GU");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

// ============================================================================
// Ada Native IMMA.16864.S4.U4 G=64 Prefill (0x4B400000 seed, zero I2F, zero unpack)
// Supports 1-term (524 TOPS) and 2-term residual s4 (reusing W_q/W_sz/bf & iacc in-place)
// ============================================================================
constexpr int kImmaG64BM = 64;
constexpr int kImmaG64Smem    = 3 * (64 * 64 + 128 * 64 + 64 * 2 * 8 + 128 * 2 * 4);       // 43,008 B (ST=3, 2 CTAs/SM)
constexpr int kImmaG64TwoSmem = 2 * (2 * 64 * 64 + 128 * 64 + 2 * 64 * 2 * 8 + 128 * 2 * 4); // 38,912 B (ST=2, 2 CTAs/SM)

__device__ __forceinline__ void imma_cp16z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void imma_cp8z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void imma_mma_s4u4(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int imma_sw64(int row, int byte) {
    return (row << 6) + (byte ^ (((row >> 1) & 3) << 4));
}

template <int K, bool FROM_F16, bool TWO>
__global__ void imma_fwht_quant_s4_g64_kernel(
    const void* __restrict__ src, int64_t ld,
    const int32_t* __restrict__ bounds, int n_exp,
    uint8_t* __restrict__ dst_s4, float2* __restrict__ dst_sz,
    uint8_t* __restrict__ dst_s4_2, float2* __restrict__ dst_sz_2, int64_t total_rows
) {
    constexpr int THREADS = K / 4;
    constexpr int GRP_LANES = 16;
    constexpr int NGRP = K / 64;
    const int64_t r0 = bounds ? (int64_t) bounds[0] : 0;
    const int64_t r1 = bounds ? (int64_t) bounds[n_exp] : total_rows;
    const int tid = threadIdx.x, lane = tid & 31, base = tid << 2;
    __shared__ float smem[K];

    for (int64_t row = r0 + (int64_t) blockIdx.x; row < r1; row += (int64_t) gridDim.x) {
        float v0, v1, v2, v3;
        if constexpr (FROM_F16) {
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(src) + row * ld + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 p0 = __half22float2(h2[0]), p1 = __half22float2(h2[1]);
            v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
        } else {
            const float4 f4 = *reinterpret_cast<const float4*>(static_cast<const float*>(src) + row * ld + base);
            v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
        }
        if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
        if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
        if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
        if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
            else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
        }
        smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
        __syncthreads();
#pragma unroll
        for (int stride = 128; stride < K; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * THREADS;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        const float inv_sqrtK = (K == 512) ? 0.04419417382415922f : 0.02209708691207961f;
        v0 = smem[base + 0] * inv_sqrtK; v1 = smem[base + 1] * inv_sqrtK;
        v2 = smem[base + 2] * inv_sqrtK; v3 = smem[base + 3] * inv_sqrtK;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

        const float scale = amax > 0.0f ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int q0 = max(-7, min(7, __float2int_rn(v0 * inv_s)));
        int q1 = max(-7, min(7, __float2int_rn(v1 * inv_s)));
        int q2 = max(-7, min(7, __float2int_rn(v2 * inv_s)));
        int q3 = max(-7, min(7, __float2int_rn(v3 * inv_s)));

        uint8_t b0 = (uint8_t) ((q0 & 0xF) | ((q1 & 0xF) << 4));
        uint8_t b1 = (uint8_t) ((q2 & 0xF) | ((q3 & 0xF) << 4));
        *reinterpret_cast<uint16_t*>(dst_s4 + row * (K / 2) + (tid << 1)) = (uint16_t) b0 | ((uint16_t) b1 << 8);

        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
            qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        if ((tid & (GRP_LANES - 1)) == 0)
            dst_sz[row * NGRP + (tid / GRP_LANES)] = make_float2(scale, scale * (float) qsum);

        if constexpr (TWO) {
            const float r0v = v0 - (float) q0 * scale;
            const float r1v = v1 - (float) q1 * scale;
            const float r2v = v2 - (float) q2 * scale;
            const float r3v = v3 - (float) q3 * scale;
            float amax2 = fmaxf(fmaxf(fabsf(r0v), fabsf(r1v)), fmaxf(fabsf(r2v), fabsf(r3v)));
#pragma unroll
            for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
                amax2 = fmaxf(amax2, __shfl_xor_sync(0xffffffffu, amax2, o));
            const float scale2 = amax2 > 0.0f ? (amax2 * (1.0f / 7.0f)) : 0.0f;
            const float inv_s2 = amax2 > 0.0f ? (7.0f / amax2) : 0.0f;
            int p0 = max(-7, min(7, __float2int_rn(r0v * inv_s2)));
            int p1 = max(-7, min(7, __float2int_rn(r1v * inv_s2)));
            int p2 = max(-7, min(7, __float2int_rn(r2v * inv_s2)));
            int p3 = max(-7, min(7, __float2int_rn(r3v * inv_s2)));
            uint8_t c0 = (uint8_t) ((p0 & 0xF) | ((p1 & 0xF) << 4));
            uint8_t c1 = (uint8_t) ((p2 & 0xF) | ((p3 & 0xF) << 4));
            *reinterpret_cast<uint16_t*>(dst_s4_2 + row * (K / 2) + (tid << 1)) = (uint16_t) c0 | ((uint16_t) c1 << 8);
            int qsum2 = p0 + p1 + p2 + p3;
#pragma unroll
            for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
                qsum2 += __shfl_xor_sync(0xffffffffu, qsum2, o);
            if ((tid & (GRP_LANES - 1)) == 0)
                dst_sz_2[row * NGRP + (tid / GRP_LANES)] = make_float2(scale2, scale2 * (float) qsum2);
        }
        __syncthreads();
    }
}

struct ImmaU4Args {
    const uint8_t* blob[kMaxBatch];
    size_t w_off;
    const uint8_t* a_q;
    const float2*  a_sz;
    const uint8_t* a_q2;
    const float2*  a_sz2;
    const int32_t *bounds, *tile_off, *ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    int n, w_cols, half;
};

template <bool GATHER, bool SWIGLU, bool TWO>
__global__ __launch_bounds__(256, 2) void ada_imma_u4_g64_gemm_kernel(const ImmaU4Args a) {
    constexpr int BM = 64, BN = 128, ST = TWO ? 2 : 3;
    constexpr int WT = 2, WR = 4, WTOK = BM / WT, WROW = BN / WR;
    constexpr int MT = WTOK / 16, MR = WROW / 8;
    constexpr int A1_BYTES = BM * 64;             // 4,096 B
    constexpr int A_STAGE  = TWO ? (2 * A1_BYTES) : A1_BYTES;
    constexpr int W_STAGE  = BN * 64;             // 8,192 B
    constexpr int AS1_BYTES = BM * 2 * 8;         // 1,024 B
    constexpr int AS_STAGE = TWO ? (2 * AS1_BYTES) : AS1_BYTES;
    constexpr int WS_STAGE = BN * 2 * 4;          // 1,024 B
    constexpr int TOT_A = ST * A_STAGE;
    constexpr int TOT_W = ST * W_STAGE;
    constexpr int TOT_AS = ST * AS_STAGE;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int32_t tok_s[BM];

    int j, tp;
    if (a.tile_off) {
        const int y = a.tile_off[0] + (int) blockIdx.y;
        if (y >= a.tile_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.tile_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.tile_off[lo];
    } else {
        j = (int) blockIdx.z;
        tp = (int) blockIdx.y;
    }
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * BM;
    if (first >= cnt) return;

    const int brow0 = a.bounds[j] + first;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;

    if constexpr (GATHER) {
        if (tid < BM) tok_s[tid] = a.ids[brow0 + (first + tid < cnt ? tid : 0)];
        __syncthreads();
    }

    uint8_t* const act_s = smem;
    uint8_t* const w_s   = smem + TOT_A;
    uint8_t* const as_s  = smem + TOT_A + TOT_W;
    uint8_t* const ws_s  = smem + TOT_A + TOT_W + TOT_AS;

    const int k_tiles = a.w_cols >> 7;
    const int k_bytes = a.w_cols >> 1;
    const int n_grp   = a.w_cols >> 6;
    const uint8_t* const blob = a.blob[j];

    const int c_off = (tid & 3) << 4;
    const int r0 = tid >> 2;
    const int soff0 = imma_sw64(r0, c_off);
    const int soff1 = imma_sw64(r0 + 64, c_off);

    const bool a_ok0 = (first + r0) < cnt;
    const int src_r0 = GATHER ? tok_s[r0] : (brow0 + (a_ok0 ? r0 : 0));
    const uint8_t* const gA0  = a.a_q  + (size_t) src_r0 * k_bytes + c_off;
    const uint8_t* const gA02 = TWO ? (a.a_q2 + (size_t) src_r0 * k_bytes + c_off) : nullptr;

    const bool as_ok = (tid < BM) && ((first + tid) < cnt);
    const int src_as = GATHER ? (tid < BM ? tok_s[tid] : 0) : (brow0 + (as_ok ? tid : 0));
    const float2* const gAs  = a.a_sz  + (size_t) src_as * n_grp;
    const float2* const gAs2 = TWO ? (a.a_sz2 + (size_t) src_as * n_grp) : nullptr;

    constexpr size_t kMatStride = 589824;
    constexpr size_t kSzOff     = 524288;
    const uint8_t* gW0;
    const uint8_t* gW1;
    const __half2* gWs = nullptr;
    if constexpr (SWIGLU) {
        const int gr = rb * 64 + r0;
        gW0 = blob + (size_t) gr * k_bytes + c_off;
        gW1 = blob + kMatStride + (size_t) gr * k_bytes + c_off;
        if (tid < 64)       gWs = reinterpret_cast<const __half2*>(blob + kSzOff) + (size_t) (rb * 64 + tid) * n_grp;
        else if (tid < 128) gWs = reinterpret_cast<const __half2*>(blob + kMatStride + kSzOff) + (size_t) (rb * 64 + (tid - 64)) * n_grp;
    } else {
        const uint8_t* const base_d = blob + a.w_off;
        gW0 = base_d + (size_t) (rb * 128 + r0) * k_bytes + c_off;
        gW1 = base_d + (size_t) (rb * 128 + r0 + 64) * k_bytes + c_off;
        if (tid < 128) gWs = reinterpret_cast<const __half2*>(base_d + kSzOff) + (size_t) (rb * 128 + tid) * n_grp;
    }

    auto issue_stage = [&](int kt, int st) {
        uint8_t* const as  = act_s + st * A_STAGE;
        uint8_t* const ws  = w_s   + st * W_STAGE;
        float2*  const asc = reinterpret_cast<float2*>(as_s + st * AS_STAGE);
        __half2* const wsc = reinterpret_cast<__half2*>(ws_s + st * WS_STAGE);
        const int kb = kt << 6;

        imma_cp16z(as + soff0, gA0 + kb, a_ok0 ? 16 : 0);
        if constexpr (TWO) imma_cp16z(as + A1_BYTES + soff0, gA02 + kb, a_ok0 ? 16 : 0);
        imma_cp16z(ws + soff0, gW0 + kb, 16);
        imma_cp16z(ws + soff1, gW1 + kb, 16);
        if (tid < BM) {
            imma_cp16z(asc + tid * 2, gAs + (kt << 1), as_ok ? 16 : 0);
            if constexpr (TWO) imma_cp16z(asc + BM * 2 + tid * 2, gAs2 + (kt << 1), as_ok ? 16 : 0);
        }
        if (tid < 128) imma_cp8z(wsc + tid * 2, gWs + (kt << 1), 8);
        cp_commit();
    };

    float facc[MT][MR][4] = {};
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = (lane & 3) << 1;

    auto compute_stage = [&](int st) {
        const uint8_t* const as  = act_s + st * A_STAGE;
        const uint8_t* const ws  = w_s   + st * W_STAGE;
        const float2*  const asc = reinterpret_cast<const float2*>(as_s + st * AS_STAGE);
        const __half2* const wsc = reinterpret_cast<const __half2*>(ws_s + st * WS_STAGE);

        auto load_b = [&](int ks, unsigned (&bf)[MR][2]) {
            if constexpr (SWIGLU) {
                ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1],
                            smem_addr(ws + imma_sw64(wrw * 16 + b_row, (ks << 5) + b_col)));
                ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1],
                            smem_addr(ws + imma_sw64(64 + wrw * 16 + b_row, (ks << 5) + b_col)));
            } else {
#pragma unroll
                for (int mr = 0; mr < MR; mr += 2)
                    ldmatrix_x4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1],
                                smem_addr(ws + imma_sw64(wrw * WROW + mr * 8 + b_row, (ks << 5) + b_col)));
            }
        };
        auto run_term = [&](const uint8_t* a_buf, const float2* a_sc, int ks, const unsigned (&bf)[MR][2],
                            const float2 (&ws_r)[MR][2]) {
            unsigned af[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(a_buf + imma_sw64(wtk * WTOK + mt * 16 + a_row, (ks << 5) + a_col)));
            int iacc[MT][MR][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int q = 0; q < 4; ++q) iacc[mt][mr][q] = 0x4B400000;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
                    imma_mma_s4u4(iacc[mt][mr], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);

            float2 as_r[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r_a0 = wtk * WTOK + mt * 16 + g;
                as_r[mt][0] = a_sc[r_a0 * 2 + ks];
                as_r[mt][1] = a_sc[(r_a0 + 8) * 2 + ks];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float d0 = __fadd_rn(__int_as_float(iacc[mt][mr][2 * h]),     -12582912.0f);
                        const float d1 = __fadd_rn(__int_as_float(iacc[mt][mr][2 * h + 1]), -12582912.0f);
                        facc[mt][mr][2 * h]     = fmaf(d0, as_r[mt][h].x * ws_r[mr][0].x,
                                                       fmaf(as_r[mt][h].y, ws_r[mr][0].y, facc[mt][mr][2 * h]));
                        facc[mt][mr][2 * h + 1] = fmaf(d1, as_r[mt][h].x * ws_r[mr][1].x,
                                                       fmaf(as_r[mt][h].y, ws_r[mr][1].y, facc[mt][mr][2 * h + 1]));
                    }
        };

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned bf[MR][2];
            load_b(ks, bf);
            float2 ws_r[MR][2];
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int w_idx = SWIGLU ? ((mr < 2 ? 0 : 64) + wrw * 16 + (mr & 1) * 8 + c2)
                                         : (wrw * WROW + mr * 8 + c2);
                ws_r[mr][0] = __half22float2(wsc[w_idx * 2 + ks]);
                ws_r[mr][1] = __half22float2(wsc[(w_idx + 1) * 2 + ks]);
            }
            run_term(as, asc, ks, bf, ws_r);
            if constexpr (TWO) run_term(as + A1_BYTES, asc + BM * 2, ks, bf, ws_r);
        }
    };

    if constexpr (ST == 3) {
        if (k_tiles > 0) issue_stage(0, 0);
        if (k_tiles > 1) issue_stage(1, 1);
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) cp_wait<1>();
            else                  cp_wait<0>();
            __syncthreads();
            if (kt + 2 < k_tiles) issue_stage(kt + 2, (kt + 2) % 3);
            compute_stage(kt % 3);
        }
    } else {
        if (k_tiles > 0) issue_stage(0, 0);
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) {
                issue_stage(kt + 1, (kt + 1) & 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            compute_stage(kt & 1);
            __syncthreads();
        }
    }

    const int base_m = wtk * WTOK + g;
    if constexpr (SWIGLU) {
        const float4 unit_tail = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
#pragma unroll
                for (int mr = 0; mr < 2; ++mr) {
                    const int col = rb * 64 + wrw * 16 + mr * 8 + c2;
                    const float v0 = ada_swiglu_plain(facc[mt][mr][2 * h],     facc[mt][mr + 2][2 * h],     unit_tail);
                    const float v1 = ada_swiglu_plain(facc[mt][mr][2 * h + 1], facc[mt][mr + 2][2 * h + 1], unit_tail);
                    *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                }
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int col = rb * BN + wrw * WROW + mr * 8 + c2;
                    const float v0 = facc[mt][mr][2 * h], v1 = facc[mt][mr][2 * h + 1];
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
    }
}

inline void ensure_imma_u4_g64_smem(int dev) {
    static std::atomic<bool> raised[64];
    if (raised[dev].load(std::memory_order_acquire)) return;
    auto opt = [](auto fn, int sm) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm), "imma u4 smem");
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), "imma u4 carveout");
    };
    opt(ada_imma_u4_g64_gemm_kernel<true,  true,  false>, kImmaG64Smem);
    opt(ada_imma_u4_g64_gemm_kernel<true,  true,  true>,  kImmaG64TwoSmem);
    opt(ada_imma_u4_g64_gemm_kernel<false, false, false>, kImmaG64Smem);
    opt(ada_imma_u4_g64_gemm_kernel<false, false, true>,  kImmaG64TwoSmem);
    raised[dev].store(true, std::memory_order_release);
}

constexpr int kW4A8Smem = 2 * (128 * 64) + 2 * (128 * 48) + (128 * 64) + 128 * 4; // 37,376 B

__device__ __forceinline__ float w4a8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float w4a8_i32_to_f32(int s) {
    // Exact for |s| < 2^22; subtract bias before FP32 multiply/accumulate.
    uint32_t bits = (uint32_t(s) & 0x007FFFFFu) ^ 0x4B400000u;
    return __uint_as_float(bits) - 12582912.0f;
}

__device__ __forceinline__ float ada_ue4m3_to_f32_sw(uint32_t c) {
    c &= 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * 0.001953125f;
    return __uint_as_float((c << 20) + 0x3C000000u);
}
__device__ __forceinline__ void w4a8_ue4m3x4(uint32_t sc4, float& s0, float& s1, float& s2, float& s3) {
    sc4 &= 0x7F7F7F7Fu;
#if __CUDA_ARCH__ >= 890
    uint16_t lo = uint16_t(sc4 & 0xFFFFu), hi = uint16_t(sc4 >> 16);
    uint32_t h0, h1;
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h0) : "h"(lo));
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h1) : "h"(hi));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    s0 = f01.x; s1 = f01.y; s2 = f23.x; s3 = f23.y;
#else
    s0 = ada_ue4m3_to_f32_sw(sc4);
    s1 = ada_ue4m3_to_f32_sw(sc4 >> 8);
    s2 = ada_ue4m3_to_f32_sw(sc4 >> 16);
    s3 = ada_ue4m3_to_f32_sw(sc4 >> 24);
#endif
}

// WMODE: 0=NVINT4 (-7..7), 1=NVFP4 (E2M1*2), 2=LM_31 (+/-{1,4,7,10,14,18,23,31})
template <int WMODE>
__device__ __forceinline__ int w4a8_dec_nib(uint32_t nib) {
    if constexpr (WMODE == 1) {
        int pos = int((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu);
        return (nib & 8u) ? -pos : pos;
    } else if constexpr (WMODE == 2) {
        int pos = int(__byte_perm(0x0A070401u, 0x1F17120Eu, nib & 7u) & 0xFFu);
        return (nib & 8u) ? -pos : pos;
    } else {
        return int(int8_t((nib & 0xFu) << 4) >> 4);
    }
}

template <int WMODE>
__device__ __forceinline__ uint32_t w4a8_unpack_lo4(uint32_t w32, int m8) {
    constexpr int SH = (WMODE == 2) ? 5 : 4;
    constexpr int RD = (WMODE == 2) ? 16 : 8;
    int q0 = (w4a8_dec_nib<WMODE>(w32)       * m8 + RD) >> SH;
    int q1 = (w4a8_dec_nib<WMODE>(w32 >> 8)  * m8 + RD) >> SH;
    int q2 = (w4a8_dec_nib<WMODE>(w32 >> 16) * m8 + RD) >> SH;
    int q3 = (w4a8_dec_nib<WMODE>(w32 >> 24) * m8 + RD) >> SH;
    return (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
           (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}
template <int WMODE>
__device__ __forceinline__ uint32_t w4a8_unpack_hi4(uint32_t w32, int m8) {
    constexpr int SH = (WMODE == 2) ? 5 : 4;
    constexpr int RD = (WMODE == 2) ? 16 : 8;
    int q0 = (w4a8_dec_nib<WMODE>(w32 >> 4)  * m8 + RD) >> SH;
    int q1 = (w4a8_dec_nib<WMODE>(w32 >> 12) * m8 + RD) >> SH;
    int q2 = (w4a8_dec_nib<WMODE>(w32 >> 20) * m8 + RD) >> SH;
    int q3 = (w4a8_dec_nib<WMODE>(w32 >> 28) * m8 + RD) >> SH;
    return (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
           (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}

template <int K, bool DO_ROT, bool FROM_F16>
__global__ void w4a8_quant_s8_kernel(
    const void* __restrict__ src, int64_t ld,
    const int32_t* __restrict__ bounds, int n_exp,
    int8_t* __restrict__ dst_s8, float* __restrict__ gs_out, int64_t total_rows
) {
    constexpr int THREADS = K / 4;
    constexpr int WARPS   = THREADS / 32;
    const int64_t r0 = bounds ? (int64_t) bounds[0] : 0;
    const int64_t r1 = bounds ? (int64_t) bounds[n_exp] : total_rows;
    const int64_t row = r0 + (int64_t) blockIdx.x;
    if (row >= r1) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, base = tid << 2;
    float v0, v1, v2, v3;
    if constexpr (FROM_F16) {
        const uint16_t* xr = static_cast<const uint16_t*>(src) + row * ld + base;
        uint2 raw = *reinterpret_cast<const uint2*>(xr);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 p0 = __half22float2(h2[0]), p1 = __half22float2(h2[1]);
        v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
    } else {
        const float4 f4 = *reinterpret_cast<const float4*>(static_cast<const float*>(src) + row * ld + base);
        v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
    }

    __shared__ float s_max[WARPS];
    if constexpr (DO_ROT) {
        __shared__ float smem[K];
        if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
        if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
        if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
        if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
            else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
        }
        smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
        __syncthreads();
#pragma unroll
        for (int stride = 128; stride < K; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * THREADS;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        const float inv_sqrtK = (K == 512) ? 0.04419417382415922f : 0.02209708691207961f;
        v0 = smem[base + 0] * inv_sqrtK; v1 = smem[base + 1] * inv_sqrtK;
        v2 = smem[base + 2] * inv_sqrtK; v3 = smem[base + 3] * inv_sqrtK;
    }

    float amax = w4a8_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = w4a8_warp_max((lane < WARPS) ? s_max[lane] : 0.0f);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float scale = s_max[0] > 0.0f ? (s_max[0] * (1.0f / 127.0f)) : 1.0f;
    const float inv_s = s_max[0] > 0.0f ? (127.0f / s_max[0]) : 0.0f;
    if (tid == 0 && gs_out) gs_out[row] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    *reinterpret_cast<uint32_t*>(dst_s8 + row * K + base) =
        (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
        (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}

template <bool GATHER, bool SWIGLU, int WMODE>
__global__ __launch_bounds__(kAdaThreads, 2) void ada_w4a8_gemm_kernel(const AdaGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kAdaBT];

    int j, tp;
    if (a.blk_off) {
        const int y = a.blk_off[0] + (int) blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    } else {
        j = (int) blockIdx.z;
        tp = (int) blockIdx.y;
    }
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * kAdaBT;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols >> 6;
    const size_t row_bytes = (size_t) nkt * kAdaBBlockBytes;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const int8_t* a_s8 = reinterpret_cast<const int8_t*>(a.a16);

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    int8_t*  As     = reinterpret_cast<int8_t*>(smem);
    uint8_t* Bs_raw = smem + 16384;
    int8_t*  Bs     = reinterpret_cast<int8_t*>(smem + 28672);
    float*   B_sc   = reinterpret_cast<float*>(smem + 36864);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int gid = lane >> 2, tig = lane & 3;
    const int a_lane_row = lane & 15, a_lane_c16 = lane >> 4;
    const int b_lane_row = lane & 7,  b_lane_c16 = (lane >> 3) & 1;

    const int a_r0 = tid >> 2, a_r1 = (tid + 256) >> 2, a_c16 = tid & 3;
    const int a_soff0 = (a_r0 << 6) + ((a_c16 ^ ((a_r0 >> 1) & 3)) << 4);
    const int a_soff1 = (a_r1 << 6) + ((a_c16 ^ ((a_r1 >> 1) & 3)) << 4);
    const int src_r0 = GATHER ? (a_r0 < ntiles * kTileTokens ? tok_s[a_r0] : tok_s[0])
                              : (brow0 + (first + a_r0 < cnt ? a_r0 : 0));
    const int src_r1 = GATHER ? (a_r1 < ntiles * kTileTokens ? tok_s[a_r1] : tok_s[0])
                              : (brow0 + (first + a_r1 < cnt ? a_r1 : 0));
    const int8_t* gA0 = a_s8 + (size_t) src_r0 * (size_t) a.w_cols + (a_c16 << 4);
    const int8_t* gA1 = a_s8 + (size_t) src_r1 * (size_t) a.w_cols + (a_c16 << 4);

    const int b_row = tid >> 1, half_k = tid & 1;
    const int b_glob_row = ada_b_row<SWIGLU>(rb, b_row, a.half);
    const uintptr_t b_base_addr = reinterpret_cast<uintptr_t>(w_src + (size_t) b_glob_row * row_bytes);
    const int b_soff0 = (b_row << 6) + ((((half_k << 1))     ^ ((b_row >> 1) & 3)) << 4);
    const int b_soff1 = (b_row << 6) + ((((half_k << 1) + 1) ^ ((b_row >> 1) & 3)) << 4);

    constexpr float MULT_S = (WMODE == 1) ? 168.0f : ((WMODE == 2) ? 128.0f : 288.0f);
    constexpr float INV_D  = (WMODE == 1) ? (1.0f / 21.0f) : ((WMODE == 2) ? 0.25f : (1.0f / 18.0f));

    auto load_stage = [&](int kt, int st) {
        const int kb = kt << 6;
        int8_t* as_st = As + st * 8192;
        uint8_t* br_st = Bs_raw + st * 6144;
        cp_async16(as_st + a_soff0, gA0 + kb);
        if (ntiles == 2) cp_async16(as_st + a_soff1, gA1 + kb);
        for (int i = tid; i < kAdaBR * 3; i += kAdaThreads) {
            const int row = i / 3, part = i - row * 3;
            const uint8_t* src_b = w_src + (size_t) ada_b_row<SWIGLU>(rb, row, a.half) * row_bytes + (size_t) kt * 36;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src_b) & ~uintptr_t(15));
            cp_async16(br_st + row * 48 + (part << 4), src_al + (part << 4));
        }
        cp_commit();
    };

    auto unpack_b = [&](int kt, int st) {
        const int pad = int((b_base_addr + (size_t) kt * 36) & 15u);
        const uint8_t* blk = Bs_raw + st * 6144 + b_row * 48 + pad;
        const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(blk);
        float s0, s1, s2, s3;
        w4a8_ue4m3x4(sc4, s0, s1, s2, s3);
        const float smax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float inv_smax = (smax > 0.0f) ? (MULT_S / smax) : 0.0f;
        if (half_k == 0) B_sc[b_row] = smax * INV_D;

        const float sa = (half_k == 0) ? s0 : s2;
        const float sb = (half_k == 0) ? s1 : s3;
        const int ma = __float2int_rn(sa * inv_smax);
        const int mb = __float2int_rn(sb * inv_smax);

        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(blk + 4 + (half_k << 4));
        const uint32_t w0 = wptr[0], w1 = wptr[1], w2 = wptr[2], w3 = wptr[3];

        uint4 out0, out1;
        out0.x = w4a8_unpack_lo4<WMODE>(w0, ma);
        out0.y = w4a8_unpack_lo4<WMODE>(w1, ma);
        out0.z = w4a8_unpack_hi4<WMODE>(w0, ma);
        out0.w = w4a8_unpack_hi4<WMODE>(w1, ma);

        out1.x = w4a8_unpack_lo4<WMODE>(w2, mb);
        out1.y = w4a8_unpack_lo4<WMODE>(w3, mb);
        out1.z = w4a8_unpack_hi4<WMODE>(w2, mb);
        out1.w = w4a8_unpack_hi4<WMODE>(w3, mb);

        *reinterpret_cast<uint4*>(Bs + b_soff0) = out0;
        *reinterpret_cast<uint4*>(Bs + b_soff1) = out1;
    };

    float facc[4][4][4] = {};

    load_stage(0, 0);
    cp_wait<0>();
    __syncthreads();
    unpack_b(0, 0);
    if (nkt > 1) load_stage(1, 1);
    __syncthreads();

    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1, nxt = st ^ 1;
        if (live) {
            const int8_t* as_st = As + st * 8192;
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                int iacc[2][4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    unsigned ra[2][4], rb_reg[4][2];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int ar = warp_m * 64 + (mh * 2 + mi) * 16 + a_lane_row;
                        const int ac = ((ks << 1) + a_lane_c16) ^ ((ar >> 1) & 3);
                        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                                    smem_addr(as_st + (ar << 6) + (ac << 4)));
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int br = ada_b_tile_row<SWIGLU>(warp_n, r) + b_lane_row;
                        const int bc = ((ks << 1) + b_lane_c16) ^ ((br >> 1) & 3);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                            : "=r"(rb_reg[r][0]), "=r"(rb_reg[r][1]) : "r"(smem_addr(Bs + (br << 6) + (bc << 4))));
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+r"(iacc[mi][r][0]), "+r"(iacc[mi][r][1]),
                                  "+r"(iacc[mi][r][2]), "+r"(iacc[mi][r][3])
                                : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                                  "r"(rb_reg[r][0]), "r"(rb_reg[r][1]));
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr0 = ada_b_tile_row<SWIGLU>(warp_n, r);
                    const float2 bsv = *reinterpret_cast<const float2*>(&B_sc[sr0 + (tig << 1)]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int mt = mh * 2 + mi;
                        facc[mt][r][0] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][0]), bsv.x, facc[mt][r][0]);
                        facc[mt][r][1] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][1]), bsv.y, facc[mt][r][1]);
                        facc[mt][r][2] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][2]), bsv.x, facc[mt][r][2]);
                        facc[mt][r][3] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][3]), bsv.y, facc[mt][r][3]);
                    }
                }
            }
        }
        if (kt + 1 < nkt) {
            cp_wait<0>();
            __syncthreads();
            unpack_b(kt + 1, nxt);
            if (kt + 2 < nkt) load_stage(kt + 2, st);
            __syncthreads();
        }
    }
    if (!live) return;

    const int base_m = warp_m * 64 + gid;
    if constexpr (SWIGLU) {
        const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
                const int64_t sc_row  = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = facc[mt][r][2 * h] * gscale,     g1 = facc[mt][r][2 * h + 1] * gscale;
                    const float u0 = facc[mt][r + 2][2 * h] * gscale, u1 = facc[mt][r + 2][2 * h + 1] * gscale;
                    const float v0 = ada_swiglu_plain(g0, u0, tail);
                    const float v1 = ada_swiglu_plain(g1, u1, tail);
                    *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                }
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[out_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kAdaBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = facc[mt][r][2 * h] * gscale, v1 = facc[mt][r][2 * h + 1] * gscale;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
    }
}

inline void ensure_w4a8_smem(int dev) {
    static std::atomic<bool> raised[64];
    if (raised[dev].load(std::memory_order_acquire)) return;
    auto opt = [](auto fn) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kW4A8Smem), "w4a8 smem");
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), "w4a8 carveout");
    };
    opt(ada_w4a8_gemm_kernel<true, true, 1>);
    opt(ada_w4a8_gemm_kernel<false, false, 1>);
    opt(ada_w4a8_gemm_kernel<true, true, 0>);
    opt(ada_w4a8_gemm_kernel<false, false, 0>);
    opt(ada_w4a8_gemm_kernel<true, true, 2>);
    opt(ada_w4a8_gemm_kernel<false, false, 2>);
    raised[dev].store(true, std::memory_order_release);
}

}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int) { return (size_t) rows * (size_t) cols * sizeof(uint16_t); }
size_t scale_count(int64_t rows, int experts) { return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens; }
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) cols * sizeof(uint16_t); }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    if (n <= 0) return;
    plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    (void) blk_gate;
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill fp4: plan_blocks supports 1..1024 experts (got %d)", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off);
    ck(cudaGetLastError(), "plan_blocks");
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, n + 1, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}
void quantize(const float* x, const int32_t* ids, const int32_t*, const int32_t*, int, void* a4, float* gs,
              int64_t cols, int64_t ld, int64_t rows, void* stream, bool) {
    if (rows <= 0) return;
    f32_to_f16_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, ids, rows, (int) cols, ld, static_cast<uint16_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize");
}
void quantize_f16(const uint16_t* x, const int32_t*, const int32_t*, int, void* a4, float* gs,
                  int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (ld == cols) {
        ck(cudaMemcpyAsync(a4, x, (size_t) rows * (size_t) cols * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "quantize_f16 copy");
    } else {
        ck(cudaMemcpy2DAsync(a4, (size_t) cols * 2, x, (size_t) ld * 2, (size_t) cols * 2, (size_t) rows,
                             cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "quantize_f16 2d");
    }
    if (gs) {
        fill_ones_kernel<<<(unsigned) ((rows + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gs, rows);
        ck(cudaGetLastError(), "quantize_f16 scales");
    }
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool, int fmt) {
    if (tokens <= 0) return;
    const bool use_imma = (fmt == 49) || (fmt == 40 && ada_use_imma_u4_g64());
    const bool use_lm31 = (fmt == 48) || (fmt == 40 && ada_use_lm31_rot());
    if (use_imma && cols == 2048) {
        uint8_t* aq = static_cast<uint8_t*>(a4);
        float2* asz = reinterpret_cast<float2*>(aq + (size_t) tokens * 1024);
        const unsigned qblk = (unsigned) std::min<int64_t>(tokens, 2048);
        if (tokens < 4096 || ada_imma_two_gu()) {
            uint8_t* aq2 = aq + (size_t) tokens * 1280;
            float2* asz2 = reinterpret_cast<float2*>(aq2 + (size_t) tokens * 1024);
            imma_fwht_quant_s4_g64_kernel<2048, false, true><<<qblk, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, aq, asz, aq2, asz2, tokens);
        } else {
            imma_fwht_quant_s4_g64_kernel<2048, false, false><<<qblk, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, aq, asz, nullptr, nullptr, tokens);
        }
        ck(cudaGetLastError(), "quantize tokens imma u4");
        return;
    }
    if ((ada_use_w4a8() || use_lm31) && cols == 2048) {
        if (use_lm31 || (fmt == 40 && ada_use_nvint4_rot()))
            w4a8_quant_s8_kernel<2048, true, false><<<(unsigned) tokens, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, static_cast<int8_t*>(a4), gs, tokens);
        else
            w4a8_quant_s8_kernel<2048, false, false><<<(unsigned) tokens, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, static_cast<int8_t*>(a4), gs, tokens);
        ck(cudaGetLastError(), "quantize tokens w4a8");
        return;
    }
    f32_to_f16_rows_kernel<<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, tokens, (int) cols, ld, static_cast<uint16_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize tokens");
}
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    if (p.n <= 0) return;
    if (p.n > kMaxExperts) {
        basalt::log::error("basalt", "prefill fp4: gather_tails supports 1..%d experts (got %d)", kMaxExperts, p.n);
        std::exit(1);
    }
    AdaGemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    ada_tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}
void run(const Product& p, void* stream) {
    const bool flat = p.base != nullptr || p.blobs != nullptr;
    if (flat) {
        if (p.n <= 0 || p.blocks <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % kAdaBK != 0 || p.n > 1024 || (p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: bad Ada shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    } else {
        if (p.n <= 0 || p.max_rows <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % kAdaBK != 0 || p.n > kMaxExperts || (p.ids != nullptr) != p.swiglu) {
            basalt::log::error("basalt", "prefill fp4: bad Ada blob shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAdaSmem), "smem");
        };
        opt(ada_gemm_kernel<true, true>);
        opt(ada_gemm_kernel<false, true>);
        opt(ada_gemm_kernel<true, false>);
        opt(ada_gemm_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    AdaGemmArgs a{};
    if (!flat) {
        for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    }
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.tail_off = p.tail_off;
    a.a16 = static_cast<const uint16_t*>(p.a4);
    a.gs = p.gs;
    a.bounds = p.bounds;
    a.blk_off = flat ? p.blk_off : nullptr;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.cg = p.gate_softcap;
    a.cu = p.up_softcap;
    a.swiglu_limit = p.swiglu_limit;
    a.gelu = p.gelu;
    const dim3 grid = flat ? dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) p.blocks)
                           : dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) ((p.max_rows + kAdaBT - 1) / kAdaBT),
                                  (unsigned) p.n);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.ids && p.swiglu)       ada_gemm_kernel<true, true><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else if (!p.ids && p.swiglu) ada_gemm_kernel<false, true><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else if (p.ids && !p.swiglu) ada_gemm_kernel<true, false><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    else                         ada_gemm_kernel<false, false><<<grid, kAdaThreads, kAdaSmem, s>>>(a);
    ck(cudaGetLastError(), "ada gemm");
}
int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int64_t kN = g.n_embd > 0 ? g.n_embd : 2560, kFF = g.ff > 0 ? g.ff : 640;
    const bool use_imma = (g.fmt == 49) || (g.fmt == 40 && ada_use_imma_u4_g64());
    const bool use_lm31 = (g.fmt == 48) || (g.fmt == 40 && ada_use_lm31_rot());
    if (use_imma && kN == 2048 && kFF == 512) {
        const int32_t* bh = g.bounds_host + i0;
        const int64_t r0 = bh[0], nr = bh[n] - r0;
        if (nr <= 0) return;
        int64_t maxr = 0;
        for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
        const cudaStream_t s = (cudaStream_t) stream;
        int dev = 0;
        ck(cudaGetDevice(&dev), "device");
        ensure_imma_u4_g64_smem(dev);

        uint16_t* h_f16_buf = reinterpret_cast<uint16_t*>(g.h);
        const unsigned blk_y = (unsigned) ((maxr + kImmaG64BM - 1) / kImmaG64BM);
        const uint8_t* aqx = static_cast<const uint8_t*>(g.a4x);
        const float2* aszx = reinterpret_cast<const float2*>(aqx + (size_t) g.tokens * 1024);

        const uint8_t* aqx2 = aqx + (size_t) g.tokens * 1280;
        const float2* aszx2 = reinterpret_cast<const float2*>(aqx2 + (size_t) g.tokens * 1024);
        ImmaU4Args gu{};
        for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
        gu.w_off = 0; gu.a_q = aqx; gu.a_sz = aszx; gu.a_q2 = aqx2; gu.a_sz2 = aszx2;
        gu.bounds = g.bounds_dev + i0; gu.ids = g.ids;
        gu.dst_f16 = h_f16_buf - r0 * kFF; gu.ld_dst = kFF;
        gu.n = n; gu.w_cols = (int) kN; gu.half = (int) kFF;
        if (g.tokens < 4096 || ada_imma_two_gu())
            ada_imma_u4_g64_gemm_kernel<true, true, true><<<dim3((unsigned) (2 * kFF / 128), blk_y, (unsigned) n), 256, kImmaG64TwoSmem, s>>>(gu);
        else
            ada_imma_u4_g64_gemm_kernel<true, true, false><<<dim3((unsigned) (2 * kFF / 128), blk_y, (unsigned) n), 256, kImmaG64Smem, s>>>(gu);
        ck(cudaGetLastError(), "re imma u4 gu");

        rebase(g.bounds_dev + i0, n, g.rel, stream);
        uint8_t* aqh = static_cast<uint8_t*>(g.a4h);
        float2* aszh = reinterpret_cast<float2*>(aqh + (size_t) nr * 256);
        uint8_t* aqh2 = aqh + (size_t) nr * 320;
        float2* aszh2 = reinterpret_cast<float2*>(aqh2 + (size_t) nr * 256);
        const unsigned qblk = (unsigned) std::min<int64_t>(nr, 2048);
        imma_fwht_quant_s4_g64_kernel<512, true, true><<<qblk, 128, 0, s>>>(
            h_f16_buf, kFF, nullptr, 0, aqh, aszh, aqh2, aszh2, nr);
        ck(cudaGetLastError(), "re imma u4 qh");

        ImmaU4Args dn{};
        for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
        dn.w_off = g.down_off; dn.a_q = aqh; dn.a_sz = aszh; dn.a_q2 = aqh2; dn.a_sz2 = aszh2;
        dn.bounds = g.rel; dn.dst = g.dm + r0 * kN; dn.ld_dst = kN;
        dn.n = n; dn.w_cols = (int) kFF; dn.half = (int) (kN / 2);
        ada_imma_u4_g64_gemm_kernel<false, false, true><<<dim3((unsigned) (kN / 128), blk_y, (unsigned) n), 256, kImmaG64TwoSmem, s>>>(dn);
        ck(cudaGetLastError(), "re imma u4 dn");
        return;
    }
    if ((ada_use_w4a8() || use_lm31) && kN == 2048 && kFF == 512) {
        const int32_t* bh = g.bounds_host + i0;
        const int64_t r0 = bh[0], nr = bh[n] - r0;
        if (nr <= 0) return;
        int64_t maxr = 0;
        for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
        const cudaStream_t s = (cudaStream_t) stream;
        const bool lm31 = use_lm31;
        const bool rot = lm31 || (g.fmt == 40 && ada_use_nvint4_rot());
        int dev = 0;
        ck(cudaGetDevice(&dev), "device");
        ensure_w4a8_smem(dev);

        uint16_t* h_f16_buf = reinterpret_cast<uint16_t*>(g.h);
        const unsigned blk_y = (unsigned) ((maxr + kAdaBT - 1) / kAdaBT);
        dim3 g_gu((unsigned) (2 * kFF / kAdaBR), blk_y, (unsigned) n);
        dim3 g_dn((unsigned) (kN / kAdaBR), blk_y, (unsigned) n);

        AdaGemmArgs gu{};
        for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
        gu.w_off = 0; gu.tail_off = g.tail_off;
        gu.a16 = static_cast<const uint16_t*>(g.a4x); gu.gs = g.gsx;
        gu.bounds = g.bounds_dev + i0; gu.ids = g.ids;
        gu.dst_f16 = h_f16_buf - r0 * kFF; gu.ld_dst = kFF;
        gu.n = n; gu.w_cols = (int) kN; gu.half = (int) kFF;
        if (lm31)     ada_w4a8_gemm_kernel<true, true, 2><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        else if (rot) ada_w4a8_gemm_kernel<true, true, 0><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        else          ada_w4a8_gemm_kernel<true, true, 1><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        ck(cudaGetLastError(), "re w4a8 gu");

        rebase(g.bounds_dev + i0, n, g.rel, stream);
        if (rot) w4a8_quant_s8_kernel<512, true, true><<<(unsigned) nr, 128, 0, s>>>(
                     h_f16_buf, kFF, nullptr, 0, static_cast<int8_t*>(g.a4h), g.gsh, nr);
        else     w4a8_quant_s8_kernel<512, false, true><<<(unsigned) nr, 128, 0, s>>>(
                     h_f16_buf, kFF, nullptr, 0, static_cast<int8_t*>(g.a4h), g.gsh, nr);
        ck(cudaGetLastError(), "re w4a8 qh");

        AdaGemmArgs dn{};
        for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
        dn.w_off = g.down_off; dn.a16 = static_cast<const uint16_t*>(g.a4h); dn.gs = g.gsh;
        dn.bounds = g.rel; dn.dst = g.dm + r0 * kN; dn.ld_dst = kN;
        dn.n = n; dn.w_cols = (int) kFF; dn.half = (int) (kN / 2);
        if (lm31)     ada_w4a8_gemm_kernel<false, false, 2><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        else if (rot) ada_w4a8_gemm_kernel<false, false, 0><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        else          ada_w4a8_gemm_kernel<false, false, 1><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        ck(cudaGetLastError(), "re w4a8 dn");
        return;
    }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0];
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst_f16 = static_cast<uint16_t*>(g.a4h) - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = nullptr; dn.bounds = g.rel;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}
int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}


bool batch_supported() { return true; }
bool tma_fits(int n_embd, int ff) {
    return n_embd > 0 && ff > 0 && (2 * ff) % kAdaBR == 0 && n_embd % kAdaBR == 0 &&
           n_embd % kAdaBK == 0 && ff % kAdaBK == 0;
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, int fmt) {
    if (tokens <= 0) return;
    const bool use_imma = (fmt == 49) || (fmt == 40 && ada_use_imma_u4_g64());
    const bool use_lm31 = (fmt == 48) || (fmt == 40 && ada_use_lm31_rot());
    if (use_imma && cols == 2048) {
        uint8_t* aq = static_cast<uint8_t*>(a4);
        float2* asz = reinterpret_cast<float2*>(aq + (size_t) tokens * 1024);
        const unsigned qblk = (unsigned) std::min<int64_t>(tokens, 2048);
        if (tokens < 4096 || ada_imma_two_gu()) {
            uint8_t* aq2 = aq + (size_t) tokens * 1280;
            float2* asz2 = reinterpret_cast<float2*>(aq2 + (size_t) tokens * 1024);
            imma_fwht_quant_s4_g64_kernel<2048, true, true><<<qblk, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, aq, asz, aq2, asz2, tokens);
        } else {
            imma_fwht_quant_s4_g64_kernel<2048, true, false><<<qblk, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, aq, asz, nullptr, nullptr, tokens);
        }
        ck(cudaGetLastError(), "quantize tokens f16 imma u4");
        return;
    }
    if ((ada_use_w4a8() || use_lm31) && cols == 2048) {
        if (use_lm31 || (fmt == 40 && ada_use_nvint4_rot()))
            w4a8_quant_s8_kernel<2048, true, true><<<(unsigned) tokens, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, static_cast<int8_t*>(a4), gs, tokens);
        else
            w4a8_quant_s8_kernel<2048, false, true><<<(unsigned) tokens, 512, 0, (cudaStream_t) stream>>>(
                x, ld, nullptr, 0, static_cast<int8_t*>(a4), gs, tokens);
        ck(cudaGetLastError(), "quantize tokens f16 w4a8");
        return;
    }
    if (gs) {
        fill_ones_kernel<<<(unsigned) ((tokens + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gs, tokens);
        ck(cudaGetLastError(), "ada quantize_tokens_f16 scales");
    }
    if (ld == cols) {
        ck(cudaMemcpyAsync(a4, x, (size_t) tokens * (size_t) cols * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "ada quantize_tokens_f16 copy");
    } else {
        ck(cudaMemcpy2DAsync(a4, (size_t) cols * 2, x, (size_t) ld * 2, (size_t) cols * 2, (size_t) tokens,
                             cudaMemcpyDeviceToDevice, (cudaStream_t) stream),
           "ada quantize_tokens_f16 2d");
    }
}
void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch) {
        basalt::log::error("basalt", "prefill fp4: Ada batch of %d experts exceeds %d", b.n, kMaxBatch);
        std::exit(1);
    }
    const int kN = b.n_embd, kFF = b.ff;
    if (kN <= 0 || kFF <= 0 || (2 * kFF) % kAdaBR != 0 || kN % kAdaBR != 0 || kN % kAdaBK != 0 || kFF % kAdaBK != 0) {
        basalt::log::error("basalt", "prefill fp4: bad Ada batch widths n_embd=%d ff=%d", kN, kFF);
        std::exit(1);
    }
    static std::atomic<bool> batch_raised[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (!batch_raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAdaSmem), "smem");
            ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), "carveout");
        };
        opt(ada_gemm_kernel<true, true>);
        opt(ada_gemm_kernel<false, false>);
        batch_raised[dev].store(true, std::memory_order_release);
    }
    const int64_t blocks = max_blocks(b.total_rows, b.n);
    const cudaStream_t s = (cudaStream_t) stream;

    const bool use_imma = (b.fmt == 49) || (b.fmt == 40 && ada_use_imma_u4_g64());
    const bool use_lm31 = (b.fmt == 48) || (b.fmt == 40 && ada_use_lm31_rot());
    if (use_imma && kN == 2048 && kFF == 512 && b.h_bf16 && b.tile_off) {
        ensure_imma_u4_g64_smem(dev);
        const int64_t tiles64 = (b.total_rows + kImmaG64BM - 1) / kImmaG64BM + b.n;
        const uint8_t* aqx = static_cast<const uint8_t*>(b.a4x);
        const float2* aszx = reinterpret_cast<const float2*>(aqx + (size_t) b.tokens * 1024);

        const bool two_gu = ada_imma_two_gu();
        const uint8_t* aqx2 = aqx + (size_t) b.tokens * 1280;
        const float2* aszx2 = reinterpret_cast<const float2*>(aqx2 + (size_t) b.tokens * 1024);
        ImmaU4Args gu{};
        for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
        gu.w_off = 0; gu.a_q = aqx; gu.a_sz = aszx; gu.a_q2 = aqx2; gu.a_sz2 = aszx2;
        gu.bounds = b.bounds; gu.tile_off = b.tile_off; gu.ids = b.ids;
        gu.dst_f16 = b.h_bf16; gu.ld_dst = kFF; gu.n = b.n; gu.w_cols = kN; gu.half = kFF;
        if (two_gu)
            ada_imma_u4_g64_gemm_kernel<true, true, true><<<dim3((unsigned) (2 * kFF / 128), (unsigned) tiles64, 1), 256, kImmaG64TwoSmem, s>>>(gu);
        else
            ada_imma_u4_g64_gemm_kernel<true, true, false><<<dim3((unsigned) (2 * kFF / 128), (unsigned) tiles64, 1), 256, kImmaG64Smem, s>>>(gu);
        ck(cudaGetLastError(), "ada imma u4 gu");

        uint8_t* aqh = static_cast<uint8_t*>(b.a4h);
        float2* aszh = reinterpret_cast<float2*>(aqh + (size_t) b.total_rows * 256);
        uint8_t* aqh2 = aqh + (size_t) b.total_rows * 320;
        float2* aszh2 = reinterpret_cast<float2*>(aqh2 + (size_t) b.total_rows * 256);
        const unsigned qblk = (unsigned) std::min<int64_t>(b.total_rows, 2048);
        imma_fwht_quant_s4_g64_kernel<512, true, true><<<qblk, 128, 0, s>>>(
            b.h_bf16, kFF, b.bounds, b.n, aqh, aszh, aqh2, aszh2, b.total_rows);
        ck(cudaGetLastError(), "ada imma u4 qh");

        ImmaU4Args dn{};
        for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
        dn.w_off = b.down_off; dn.a_q = aqh; dn.a_sz = aszh; dn.a_q2 = aqh2; dn.a_sz2 = aszh2;
        dn.bounds = b.bounds; dn.tile_off = b.tile_off;
        dn.dst = b.dm; dn.dst_bf16 = b.dm16; dn.ld_dst = kN; dn.n = b.n; dn.w_cols = kFF; dn.half = kN / 2;
        ada_imma_u4_g64_gemm_kernel<false, false, true><<<dim3((unsigned) (kN / 128), (unsigned) tiles64, 1), 256, kImmaG64TwoSmem, s>>>(dn);
        ck(cudaGetLastError(), "ada imma u4 dn");
        return;
    }
    if ((ada_use_w4a8() || use_lm31) && kN == 2048 && kFF == 512 && b.h_bf16 && b.gsh) {
        const bool lm31 = use_lm31;
        const bool rot = lm31 || (b.fmt == 40 && ada_use_nvint4_rot());
        ensure_w4a8_smem(dev);

        AdaGemmArgs gu{};
        for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
        gu.w_off = 0; gu.tail_off = b.tail_off;
        gu.a16 = static_cast<const uint16_t*>(b.a4x); gu.gs = b.gsx;
        gu.bounds = b.bounds; gu.blk_off = b.blk_off; gu.ids = b.ids;
        gu.dst_f16 = b.h_bf16; gu.ld_dst = kFF; gu.n = b.n; gu.w_cols = kN; gu.half = kFF;
        dim3 g_gu((unsigned) (2 * kFF / kAdaBR), (unsigned) blocks, 1);
        if (lm31)     ada_w4a8_gemm_kernel<true, true, 2><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        else if (rot) ada_w4a8_gemm_kernel<true, true, 0><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        else          ada_w4a8_gemm_kernel<true, true, 1><<<g_gu, kAdaThreads, kW4A8Smem, s>>>(gu);
        ck(cudaGetLastError(), "ada w4a8 gu");

        if (rot) w4a8_quant_s8_kernel<512, true, true><<<(unsigned) b.total_rows, 128, 0, s>>>(
                     b.h_bf16, kFF, b.bounds, b.n, static_cast<int8_t*>(b.a4h), b.gsh, b.total_rows);
        else     w4a8_quant_s8_kernel<512, false, true><<<(unsigned) b.total_rows, 128, 0, s>>>(
                     b.h_bf16, kFF, b.bounds, b.n, static_cast<int8_t*>(b.a4h), b.gsh, b.total_rows);
        ck(cudaGetLastError(), "ada w4a8 qh");

        AdaGemmArgs dn{};
        for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
        dn.w_off = b.down_off; dn.a16 = static_cast<const uint16_t*>(b.a4h); dn.gs = b.gsh;
        dn.bounds = b.bounds; dn.blk_off = b.blk_off;
        dn.dst = b.dm; dn.dst_bf16 = b.dm16; dn.ld_dst = kN; dn.n = b.n; dn.w_cols = kFF; dn.half = kN / 2;
        dim3 g_dn((unsigned) (kN / kAdaBR), (unsigned) blocks, 1);
        if (lm31)     ada_w4a8_gemm_kernel<false, false, 2><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        else if (rot) ada_w4a8_gemm_kernel<false, false, 0><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        else          ada_w4a8_gemm_kernel<false, false, 1><<<g_dn, kAdaThreads, kW4A8Smem, s>>>(dn);
        ck(cudaGetLastError(), "ada w4a8 dn");
        return;
    }

    AdaGemmArgs gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0; gu.tail_off = b.tail_off;
    gu.a16 = static_cast<const uint16_t*>(b.a4x);
    gu.gs = b.gsx;
    gu.bounds = b.bounds; gu.blk_off = b.blk_off; gu.ids = b.ids;
    gu.dst_f16 = static_cast<uint16_t*>(b.a4h);
    gu.ld_dst = kFF; gu.n = b.n; gu.w_cols = kN; gu.half = kFF;
    ada_gemm_kernel<true, true><<<dim3((unsigned) (2 * kFF / kAdaBR), (unsigned) blocks, 1), kAdaThreads, kAdaSmem, s>>>(gu);
    ck(cudaGetLastError(), "ada batch gu");

    AdaGemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off;
    dn.a16 = static_cast<const uint16_t*>(b.a4h);
    dn.gs = nullptr;
    dn.bounds = b.bounds; dn.blk_off = b.blk_off;
    dn.dst = b.dm; dn.dst_bf16 = b.dm16; dn.ld_dst = kN;
    dn.n = b.n; dn.w_cols = kFF; dn.half = kN / 2;
    ada_gemm_kernel<false, false><<<dim3((unsigned) (kN / kAdaBR), (unsigned) blocks, 1), kAdaThreads, kAdaSmem, s>>>(dn);
    ck(cudaGetLastError(), "ada batch dn");
}
void warm() {}

}  // namespace basalt::prefill::fp4

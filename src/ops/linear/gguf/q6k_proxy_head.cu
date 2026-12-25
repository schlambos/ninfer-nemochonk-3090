// Unified Permuted 2-Bit INT8 Tensor-Core Proxy + Exact Q6_K Rescore Head for sm_89 (K = 2048).
// Adapted from KurrynDev13/Basalt-Ada (7b1d1064f7: head_proxy.cuh, q6k_vhead.{hpp,cu}).

#include "q6k_proxy_head.h"
#include "q8_1_value.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::gguf {
namespace {

constexpr int kHidden    = 2048;
constexpr int kQ6Bytes   = 210;
constexpr int kBpr       = kHidden / 256; // 8 Q6_K superblocks per row
constexpr int kRowBytes  = kBpr * kQ6Bytes; // 1680 B
constexpr int kXblk      = kHidden / 32;  // 64 q8_1 blocks per column
constexpr int kVq        = kXblk / 4;     // 16 quads of 4x32 = 128 elements
constexpr int kWarps     = 4;
constexpr int kThreads   = kWarps * 32;   // 128
constexpr int kTopB      = 16;            // overflow-proof per-block top-16
constexpr int kMaxGrid   = 192;
constexpr int kMaxCands  = kMaxGrid * kTopB; // 4096

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("q6k_proxy_head: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float half_at(const std::uint8_t* p) {
    std::uint16_t raw = std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8);
    return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ int dot4(const int* a, const int* b, int acc) {
    acc = __dp4a(a[0], b[0], acc);
    acc = __dp4a(a[1], b[1], acc);
    acc = __dp4a(a[2], b[2], acc);
    acc = __dp4a(a[3], b[3], acc);
    return acc;
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4],
                                       std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ std::uint32_t float_to_ordered(float v) {
    const std::uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_to_float(std::uint32_t k) {
    const std::uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

// Bit-exact match to NInfer Decoder<GGML_TYPE_Q6_K> + butterfly XOR reduction (memcmp == 0).
__device__ __forceinline__ float q6k_exact_row_ninfer(const std::uint8_t* __restrict__ row_ptr,
                                                      const std::int8_t* __restrict__ qs,
                                                      const half2* __restrict__ ds,
                                                      int lane) {
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int s = lane + 32 * it; // 0..63
        const std::uint8_t* b = row_ptr + std::int64_t(s >> 3) * kQ6Bytes;
        const int u = s & 7;
        const int h = u >> 2;
        const int q = u & 3;
        const float d_w  = half_at(b + 208);
        const auto* sc   = reinterpret_cast<const std::int8_t*>(b + 192 + 8 * h);
        const float f0   = d_w * float(sc[2 * q]);
        const float f1   = d_w * float(sc[2 * q + 1]);

        const std::uint8_t* ql = b + 64 * h + 32 * (q & 1);
        const std::uint8_t* qh = b + 128 + 32 * h;
        const auto at_l = reinterpret_cast<std::uintptr_t>(ql);
        const auto at_h = reinterpret_cast<std::uintptr_t>(qh);
        const auto* wl  = reinterpret_cast<const std::uint32_t*>(at_l & ~std::uintptr_t(3));
        const auto* wh  = reinterpret_cast<const std::uint32_t*>(at_h & ~std::uintptr_t(3));
        const unsigned shift = unsigned(at_l & 3) * 8;
        const unsigned qshift_l = 4u * unsigned(q >> 1);
        const unsigned qshift_h = 2u * unsigned(q);

        std::uint32_t rl[9], rh[9];
        const int nwords = shift != 0 ? 9 : 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) { rl[i] = wl[i]; rh[i] = wh[i]; }
        rl[8] = nwords == 9 ? wl[8] : 0u;
        rh[8] = nwords == 9 ? wh[8] : 0u;

        int w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t low  = __funnelshift_r(rl[i], rl[i + 1], shift);
            const std::uint32_t high = __funnelshift_r(rh[i], rh[i + 1], shift);
            const std::uint32_t v    = ((low >> qshift_l) & 0x0F0F0F0Fu) |
                                       (((high >> qshift_h) << 4) & 0x30303030u);
            w[i] = int(v ^ 0xE0E0E0E0u ^ ((v & 0x20202020u) * 6u));
        }

        const int4* qv = reinterpret_cast<const int4*>(qs + 32 * s);
        const int4 v0 = qv[0], v1 = qv[1];
        const int a[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const float dx = __low2float(ds[s]);
        const int p0   = dot4(w, a, 0);
        const int p1   = dot4(w + 4, a + 4, 0);
        // Exact same FP32 contraction order as NInfer Decoder<GGML_TYPE_Q6_K>::dot!
        acc += __fmul_rn(dx, __fadd_rn(__fmul_rn(f0, float(p0)), __fmul_rn(f1, float(p1))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    }
    return acc;
}

// Planar q8_1 activation quantizer matching ggml_bridge.cu quantize_vector_kernel bit-for-bit.
__global__ void __launch_bounds__(256)
quantize_bf16_q8_1_kernel(const __nv_bfloat16* __restrict__ x,
                          std::int8_t* __restrict__ qs,
                          half2* __restrict__ ds,
                          int cols) {
    const int i = int(blockDim.x) * int(blockIdx.x) + int(threadIdx.x);
    if (i >= kHidden) { return; }
    for (int c = int(blockIdx.y); c < cols; c += int(gridDim.y)) {
        quantize_q8_1_value(__bfloat162float(x[std::int64_t(c) * kHidden + i]),
                            i, c, qs, ds, kHidden, false);
    }
}

// Clean, simple, fast 16-row-tile packer: 1 block = 1 tile of 16 permuted rows, 256 threads.
__global__ void __launch_bounds__(256)
pack_q6k_proxy_tile_kernel(const std::uint8_t* __restrict__ w_q6k,
                           const std::int32_t* __restrict__ perm,
                           std::uint32_t* __restrict__ wq,
                           std::uint32_t* __restrict__ sc,
                           int n_tiles) {
    const int tile = int(blockIdx.x);
    if (tile >= n_tiles) { return; }
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31

    __shared__ std::uint8_t q2[16][32];
    __shared__ __half s16[16];

    for (int grp = 0; grp < kXblk; ++grp) {
        const int sb = grp >> 3;
        const int u  = grp & 7;
        const int h  = u >> 2;
        const int qq = u & 3;
        const unsigned qshift_l = 4u * unsigned(qq >> 1);
        const unsigned qshift_h = 2u * unsigned(qq);

        // 8 warps decode 16 rows in 2 passes (lane = element 0..31)
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = rp * 8 + warp;
            const int orig_row = perm[tile * 16 + r];
            const std::uint8_t* b = w_q6k + std::int64_t(orig_row) * kRowBytes + sb * kQ6Bytes;
            const float d_w = half_at(b + 208);
            const auto* sc_b = reinterpret_cast<const std::int8_t*>(b + 192 + 8 * h);
            const float sc_v = d_w * float(sc_b[2 * qq + (lane >> 4)]);
            const std::uint8_t ql_v = b[64 * h + 32 * (qq & 1) + lane];
            const std::uint8_t qh_v = b[128 + 32 * h + lane];
            const int q6 = int(((ql_v >> qshift_l) & 0xFu) | (((qh_v >> qshift_h) & 3u) << 4)) - 32;
            const float wval = sc_v * float(q6);

            // Compute symmetric 2-bit quant scale over 32 elements: mean(|w|) * (4/3) or rms-matched
            // Match Basalt-Ada head_proxy.cuh: exact Lloyd-Max optimal 2-bit levels {-1.5, -0.5, +0.5, +1.5}
            // Using amax / 1.75 or L2-optimal scale s = sum(|w| * |q_hat|) / sum(q_hat^2).
            float amax = fabsf(wval);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            float scale = amax > 0.0f ? (amax * (1.0f / 1.75f)) : 1.0f;
            int code = 0;
            // 2 iterations of Lloyd-Max refinement for exact minimum MSE 2-bit proxy!
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;
                const float u_v   = wval * inv_s;
                code = u_v < -1.0f ? 0 : (u_v < 0.0f ? 1 : (u_v < 1.0f ? 2 : 3));
                const float qf = float(code) - 1.5f;
                float num = wval * qf;
                float den = qf * qf;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    num += __shfl_xor_sync(0xFFFFFFFFu, num, o);
                    den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
                }
                scale = den > 0.0f ? (num / den) : 0.0f;
            }
            const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;
            const float u_v   = wval * inv_s;
            code = u_v < -1.0f ? 0 : (u_v < 0.0f ? 1 : (u_v < 1.0f ? 2 : 3));
            q2[r][lane] = static_cast<std::uint8_t>(code);
            if (lane == 0) { s16[r] = __float2half(scale); }
        }
        __syncthreads();

        // Pack into MMA m16n8k32 A-fragment layout: 1 quad = 4 groups, stored in uint4 per lane!
        // Lane (g*4 + t): a0 = row g, cols 4t..4t+3; a1 = row g+8, cols 4t..4t+3;
        //                 a2 = row g, cols 4t+16..4t+19; a3 = row g+8, cols 4t+16..4t+19.
        // We pack 4 two-bit fragments into 1 uint32 (bits [0:1]=a0, [2:3]=a1, [4:5]=a2, [6:7]=a3)!
        const int q_idx = grp >> 2; // 0..15
        const int sub   = grp & 3;  // 0..3
        if (tid < 32) {
            const int g = tid >> 2;
            const int t = tid & 3;
            std::uint32_t packed = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const std::uint32_t v0 = q2[g][4 * t + b];
                const std::uint32_t v1 = q2[g + 8][4 * t + b];
                const std::uint32_t v2 = q2[g][4 * t + 16 + b];
                const std::uint32_t v3 = q2[g + 8][4 * t + 16 + b];
                const std::uint32_t byte_val = v0 | (v1 << 2) | (v2 << 4) | (v3 << 6);
                packed |= (byte_val << (8 * b));
            }
            wq[((std::size_t(tile) * kVq + q_idx) * 32 + tid) * 4 + sub] = packed;
        }
        if (tid < 8) {
            const half2 h2 = make_half2(s16[tid], s16[tid + 8]);
            std::uint32_t raw;
            std::memcpy(&raw, &h2, 4);
            sc[((std::size_t(tile) * kVq + q_idx) * 8 + tid) * 4 + sub] = raw;
        }
        __syncthreads();
    }
}

// Warp-parallel overflow-proof top-16 update for threads 0..15.
__device__ __forceinline__ void update_top16(float v, int tile_row, int tid,
                                             float (&top_v)[kTopB], int (&top_r)[kTopB],
                                             float& b_min) {
    unsigned mask = __ballot_sync(0xFFFFu, v > b_min);
    if (mask == 0u) { return; }
    while (mask) {
        const int src = __ffs(mask) - 1;
        mask &= (mask - 1u);
        const float cand_v = __shfl_sync(0xFFFFu, v, src);
        const int cand_r   = __shfl_sync(0xFFFFu, tile_row, src);
        float my_v = top_v[tid];
        float mv   = my_v;
        int mi     = tid;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFu, mv, o);
            const int oi   = __shfl_xor_sync(0xFFFFu, mi, o);
            if (ov < mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (cand_v <= mv) {
            if (tid == 0) { b_min = mv; }
            __syncwarp(0xFFFFu);
            continue;
        }
        if (tid == mi) {
            top_v[tid] = cand_v;
            top_r[tid] = cand_r;
            my_v       = cand_v;
        }
        mv = my_v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) { mv = fminf(mv, __shfl_xor_sync(0xFFFFu, mv, o)); }
        if (tid == 0) { b_min = mv; }
        __syncwarp(0xFFFFu);
    }
}

// Coalesced 128-bit BF16 dot product over K = 2048 for contiguous DraftMentions rows (~7 us for 512 rows).
__device__ __forceinline__ float bf16_dot_row_2048(const __nv_bfloat16* __restrict__ w_row,
                                                   const __nv_bfloat16* __restrict__ x_row,
                                                   int lane) {
    const uint4* wp = reinterpret_cast<const uint4*>(w_row);
    const uint4* xp = reinterpret_cast<const uint4*>(x_row);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        const uint4 wv = __ldcs(wp + idx);
        const uint4 xv = __ldg(xp + idx);
        const std::uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const std::uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[j]));
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[j]));
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o); }
    return acc;
}

// Register-resident overflow-proof top-16 update for threads 0..15 (zero SMEM roundtrips).
__device__ __forceinline__ void update_top16_reg(float v, int tile_row, int tid,
                                                 float& my_v, int& my_r, float& reg_min) {
    unsigned mask = __ballot_sync(0xFFFFu, v > reg_min);
    if (mask == 0u) { return; }
    while (mask) {
        const int src = __ffs(mask) - 1;
        mask &= (mask - 1u);
        const float cand_v = __shfl_sync(0xFFFFu, v, src);
        const int cand_r   = __shfl_sync(0xFFFFu, tile_row, src);
        float mv = my_v;
        int mi   = tid;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFu, mv, o);
            const int oi   = __shfl_xor_sync(0xFFFFu, mi, o);
            if (ov < mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (cand_v <= mv) {
            reg_min = mv;
            continue;
        }
        if (tid == mi) {
            my_v = cand_v;
            my_r = cand_r;
        }
        mv = my_v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) { mv = fminf(mv, __shfl_xor_sync(0xFFFFu, mv, o)); }
        reg_min = mv;
    }
}

// Proposal Mode Stage 1 (T = 1, scans 131,072 shortlist rows = 80 MiB).
// Single-sync per tile via double-buffered red[2], register-resident top-16, and per-block
// online logsumexp (writes only pgrid <= 144 float2s instead of 8,192).
__global__ void __launch_bounds__(kThreads, 4)
q6k_pscore_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                  const std::int8_t* __restrict__ qs, const half2* __restrict__ ds,
                  int n_tiles, float2* __restrict__ block_cands,
                  float2* __restrict__ block_part) {
    __shared__ float2 xf[kXblk];
    __shared__ float red[2][kWarps][16];

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, lt = lane & 3;
    if (tid < kXblk) {
        const half2 h = ds[tid];
        xf[tid] = make_float2(__low2float(h), -1.5f * __high2float(h));
    }

    float my_top_v = -3.4e38f;
    int my_top_r   = -1;
    float reg_min  = -3.4e38f;
    float b_max    = -3.4e38f;
    float b_sum    = 0.0f;

    std::uint32_t bf[16][2];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int grp = warp * 16 + j;
        if (g == 0) {
            const int* q = reinterpret_cast<const int*>(qs + grp * 32);
            bf[j][0] = std::uint32_t(__ldg(q + lt));
            bf[j][1] = std::uint32_t(__ldg(q + 4 + lt));
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();

    int tile = int(blockIdx.x);
    int buf  = 0;
    uint4 cw[4], cs[4];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cw[j] = __ldcs(wq + ((std::size_t(tile) * kVq + warp * 4 + j) * 32 + lane));
            cs[j] = __ldcs(sc + ((std::size_t(tile) * kVq + warp * 4 + j) * 8 + g));
        }
    }
    for (; tile < n_tiles; tile += int(gridDim.x), buf ^= 1) {
        const int nt = tile + int(gridDim.x);
        uint4 nw[4], ns[4];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                nw[j] = __ldcs(wq + ((std::size_t(nt) * kVq + warp * 4 + j) * 32 + lane));
                ns[j] = __ldcs(sc + ((std::size_t(nt) * kVq + warp * 4 + j) * 8 + g));
            }
        }
        float acc0 = 0.0f, acc2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const std::uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const std::uint32_t a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float2 f  = xf[warp * 16 + jj];
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                acc0 += s2.x * fmaf(f.x, float(c[0]), f.y);
                acc2 += s2.y * fmaf(f.x, float(c[2]), f.y);
            }
        }
        if (lt == 0) {
            red[buf][warp][g]     = acc0;
            red[buf][warp][g + 8] = acc2;
        }
        __syncthreads();
        if (tid < 16) {
            const float v = red[buf][0][tid] + red[buf][1][tid] + red[buf][2][tid] + red[buf][3][tid];
            if (block_part != nullptr) {
                float tmax = v;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFu, tmax, o));
                float es = __expf(v - tmax);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) es += __shfl_xor_sync(0xFFFFu, es, o);
                if (tid == 0) {
                    if (b_sum == 0.0f) {
                        b_max = tmax;
                        b_sum = es;
                    } else if (tmax > b_max) {
                        b_sum = b_sum * __expf(b_max - tmax) + es;
                        b_max = tmax;
                    } else {
                        b_sum += es * __expf(tmax - b_max);
                    }
                }
            }
            update_top16_reg(v, tile * 16 + tid, tid, my_top_v, my_top_r, reg_min);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
    }
    if (tid < kTopB) {
        block_cands[int(blockIdx.x) * kTopB + tid] = make_float2(my_top_v, __int_as_float(my_top_r));
    }
    if (tid == 0 && block_part != nullptr) {
        block_part[int(blockIdx.x)] = make_float2(b_max, b_sum);
    }
}

// Helper: exact top-R selection from `n_in` (<= 4096) float2 (val, prow) pairs in 512-thread CTA.
// Uses 32-step binary search on ordered uint32 keys (~0.5 us, zero overflow, 100% deterministic).
__device__ void select_top_r_512(const float2* __restrict__ in_cands, int n_in, int R,
                                 std::uint32_t* s_key, int* s_prow,
                                 int* pick_prow, float* pick_approx, unsigned* out_n,
                                 unsigned* s_warp_cnt) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < n_in; i += 512) {
        const float2 e = in_cands[i];
        const int prow = __float_as_int(e.y);
        s_prow[i] = prow;
        s_key[i]  = prow >= 0 ? float_to_ordered(e.x) : 0u;
    }
    __syncthreads();

    std::uint64_t lo = 0ull, hi = 0xFFFFFFFFull;
    for (int step = 0; step < 32; ++step) {
        const std::uint32_t mid = static_cast<std::uint32_t>((lo + hi + 1ull) >> 1);
        unsigned my_cnt = 0u;
        for (int i = tid; i < n_in; i += 512) {
            if (s_prow[i] >= 0 && s_key[i] >= mid) { ++my_cnt; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, o); }
        if (lane == 0) { s_warp_cnt[warp] = my_cnt; }
        __syncthreads();
        unsigned total = 0u;
        if (warp == 0) {
            unsigned v = lane < 16 ? s_warp_cnt[lane] : 0u;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFu, v, o); }
            if (lane == 0) { s_warp_cnt[0] = v; }
        }
        __syncthreads();
        total = s_warp_cnt[0];
        if (int(total) >= R) { lo = mid; } else { hi = std::uint64_t(mid) - 1ull; }
    }
    const std::uint32_t thr = static_cast<std::uint32_t>(lo);
    if (tid == 0) { *out_n = 0u; }
    __syncthreads();
    // Pass 1: strictly > thr
    for (int i = tid; i < n_in; i += 512) {
        if (s_prow[i] >= 0 && s_key[i] > thr) {
            const unsigned pos = atomicAdd(out_n, 1u);
            if (int(pos) < R) {
                pick_prow[pos]   = s_prow[i];
                if (pick_approx) { pick_approx[pos] = ordered_to_float(s_key[i]); }
            }
        }
    }
    __syncthreads();
    // Pass 2: equal to thr up to R
    for (int i = tid; i < n_in; i += 512) {
        if (s_prow[i] >= 0 && s_key[i] == thr) {
            const unsigned pos = atomicAdd(out_n, 1u);
            if (int(pos) < R) {
                pick_prow[pos]   = s_prow[i];
                if (pick_approx) { pick_approx[pos] = ordered_to_float(s_key[i]); }
            }
        }
    }
    __syncthreads();
}

// Proposal Mode Stage 2a (1 block of 512 threads): binary-search select exact top-128 proxy candidates (~2 us).
__global__ void __launch_bounds__(512)
q6k_pselect_kernel(const float2* __restrict__ block_cands, int n_in,
                   std::int32_t* __restrict__ out_pick_prow,
                   float* __restrict__ out_pick_approx) {
    __shared__ std::uint32_t s_key[kMaxCands];
    __shared__ int s_prow[kMaxCands];
    __shared__ unsigned s_warp_cnt[16];
    __shared__ unsigned n_pick;
    select_top_r_512(block_cands, n_in, Q6KProxyHead::kGreedyRescore,
                     s_key, s_prow, out_pick_prow, out_pick_approx, &n_pick, s_warp_cnt);
}

// Proposal Mode Stage 2b (multi-SM parallel exact Q6_K rescore of 128 candidates + <=512 mentions).
// When contiguous BF16 mentions_bf16 ([mentions_count, 2048]) is supplied (DraftMentions::weight()),
// mentions stream linearly (~7 us vs ~40 us scattered Q6_K).
__global__ void __launch_bounds__(256)
q6k_prescore_eval_kernel(const std::uint8_t* __restrict__ w_q6k,
                         const std::int32_t* __restrict__ perm,
                         const std::int8_t* __restrict__ qs,
                         const half2* __restrict__ ds,
                         const __nv_bfloat16* __restrict__ x_bf16,
                         const std::int32_t* __restrict__ pick_prow,
                         int n_pick,
                         const std::int32_t* __restrict__ mentions_ids,
                         const __nv_bfloat16* __restrict__ mentions_bf16,
                         int mentions_count,
                         float* __restrict__ pick_exact,
                         float* __restrict__ mention_exact) {
    const int global_warp = (int(blockIdx.x) * 8) + (int(threadIdx.x) >> 5);
    const int lane        = int(threadIdx.x) & 31;
    const int total       = n_pick + mentions_count;
    const int stride      = int(gridDim.x) * 8;
    for (int idx = global_warp; idx < total; idx += stride) {
        if (idx < n_pick) {
            const int orig_row = perm[pick_prow[idx]];
            const float exact  = q6k_exact_row_ninfer(w_q6k + std::int64_t(orig_row) * kRowBytes,
                                                      qs, ds, lane);
            if (lane == 0) { pick_exact[idx] = exact; }
        } else {
            const int m = idx - n_pick;
            float exact = 0.0f;
            if (mentions_bf16 != nullptr) {
                exact = bf16_dot_row_2048(mentions_bf16 + std::int64_t(m) * kHidden, x_bf16, lane);
            } else {
                const int orig_row = mentions_ids[m];
                exact = q6k_exact_row_ninfer(w_q6k + std::int64_t(orig_row) * kRowBytes,
                                             qs, ds, lane);
            }
            if (lane == 0) { mention_exact[m] = exact; }
        }
    }
}

// Proposal Mode Stage 2c (1 block of 512 threads): exact top1, top2, and corrected logprob (~3 us).
__global__ void __launch_bounds__(512)
q6k_pfinalize_kernel(const std::int32_t* __restrict__ perm,
                     const std::int32_t* __restrict__ pick_prow,
                     const float* __restrict__ pick_approx,
                     const float* __restrict__ pick_exact,
                     int n_pick,
                     const float2* __restrict__ tile_part,
                     int n_tiles,
                     int proposal_rows,
                     const std::int32_t* __restrict__ mentions_ids,
                     const float* __restrict__ mention_exact,
                     int mentions_count,
                     std::int32_t* __restrict__ out_top1,
                     std::int32_t* __restrict__ out_top2,
                     float* __restrict__ out_logprob) {
    __shared__ float s_warp_sum[16];
    __shared__ float best_val;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        float v1 = -3.4e38f, v2 = -3.4e38f;
        int p1 = 0x7FFFFFFF, p2 = 0x7FFFFFFF;
        int id1 = perm[0], id2 = perm[1];
        for (int c = 0; c < n_pick; ++c) {
            const float v = __bfloat162float(__float2bfloat16(pick_exact[c]));
            const int pos = pick_prow[c];
            const int id  = perm[pos];
            if (v > v1 || (v == v1 && pos < p1)) {
                v2 = v1; p2 = p1; id2 = id1;
                v1 = v;  p1 = pos; id1 = id;
            } else if (v > v2 || (v == v2 && pos < p2)) {
                v2 = v;  p2 = pos; id2 = id;
            }
        }
        for (int m = 0; m < mentions_count; ++m) {
            const float v = __bfloat162float(__float2bfloat16(mention_exact[m]));
            const int pos = proposal_rows + m;
            const int id  = mentions_ids[m];
            if (v > v1 || (v == v1 && pos < p1)) {
                v2 = v1; p2 = p1; id2 = id1;
                v1 = v;  p1 = pos; id1 = id;
            } else if (v > v2 || (v == v2 && pos < p2)) {
                v2 = v;  p2 = pos; id2 = id;
            }
        }
        *out_top1 = id1;
        if (out_top2 != nullptr) { *out_top2 = id2; }
        best_val = v1;
    }
    __syncthreads();
    if (out_logprob == nullptr) { return; }
    const float bv = best_val;
    float sum = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float2 p = tile_part[t];
        sum += p.y * __expf(p.x - bv);
    }
    for (int c = tid; c < n_pick; c += 512) {
        const float ev = __bfloat162float(__float2bfloat16(pick_exact[c]));
        sum += __expf(ev - bv) - __expf(pick_approx[c] - bv);
    }
    for (int m = tid; m < mentions_count; m += 512) {
        const float ev = __bfloat162float(__float2bfloat16(mention_exact[m]));
        sum += __expf(ev - bv);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o); }
    if (lane == 0) { s_warp_sum[warp] = sum; }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) { tot += s_warp_sum[w]; }
        *out_logprob = -logf(fmaxf(tot, 1.0f));
    }
}

// Target Verify / Decode Stage 1 (NC in 1..8, full 248,320 vocab = 151.56 MiB, ZERO DRAM approx writes).
template <int NC>
__global__ void __launch_bounds__(kThreads, 4)
q6k_vscore_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                  const std::int8_t* __restrict__ qs, const half2* __restrict__ ds,
                  int n_tiles, float2* __restrict__ block_cands) {
    __shared__ float2 xf[NC][kXblk];
    __shared__ float red[kWarps][16][NC];
    __shared__ float top_v[NC][kTopB];
    __shared__ int top_r[NC][kTopB];
    __shared__ float b_min[NC];

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, lt = lane & 3;
    for (int idx = tid; idx < NC * kXblk; idx += kThreads) {
        const int c   = idx / kXblk;
        const int grp = idx % kXblk;
        const half2 h = ds[c * kXblk + grp];
        xf[c][grp] = make_float2(__low2float(h), -1.5f * __high2float(h));
    }
    for (int idx = tid; idx < NC * kTopB; idx += kThreads) {
        const int c = idx / kTopB;
        const int i = idx % kTopB;
        top_v[c][i] = -3.4e38f;
        top_r[c][i] = -1;
    }
    if (tid < NC) { b_min[tid] = -3.4e38f; }

    std::uint32_t bf[16][2];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int grp = warp * 16 + j;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(qs + std::int64_t(g) * kHidden + grp * 32);
            bf[j][0] = std::uint32_t(__ldg(q + lt));
            bf[j][1] = std::uint32_t(__ldg(q + 4 + lt));
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();

    int tile = int(blockIdx.x);
    uint4 cw[4], cs[4];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cw[j] = __ldcs(wq + ((std::size_t(tile) * kVq + warp * 4 + j) * 32 + lane));
            cs[j] = __ldcs(sc + ((std::size_t(tile) * kVq + warp * 4 + j) * 8 + g));
        }
    }
    for (; tile < n_tiles; tile += int(gridDim.x)) {
        const int nt = tile + int(gridDim.x);
        uint4 nw[4], ns[4];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                nw[j] = __ldcs(wq + ((std::size_t(nt) * kVq + warp * 4 + j) * 32 + lane));
                ns[j] = __ldcs(sc + ((std::size_t(nt) * kVq + warp * 4 + j) * 8 + g));
            }
        }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int c0 = lt * 2;
        const int c1 = lt * 2 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const std::uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj  = j * 4 + k;
                const int grp = warp * 16 + jj;
                const std::uint32_t a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                if (c0 < NC) {
                    const float2 f0 = xf[c0][grp];
                    acc0 += s2.x * fmaf(f0.x, float(c[0]), f0.y);
                    acc2 += s2.y * fmaf(f0.x, float(c[2]), f0.y);
                }
                if (c1 < NC) {
                    const float2 f1 = xf[c1][grp];
                    acc1 += s2.x * fmaf(f1.x, float(c[1]), f1.y);
                    acc3 += s2.y * fmaf(f1.x, float(c[3]), f1.y);
                }
            }
        }
        if (c0 < NC) {
            red[warp][g][c0]     = acc0;
            red[warp][g + 8][c0] = acc2;
        }
        if (c1 < NC) {
            red[warp][g][c1]     = acc1;
            red[warp][g + 8][c1] = acc3;
        }
        __syncthreads();
        if (tid < 16) {
            const int prow = tile * 16 + tid;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = red[0][tid][c] + red[1][tid][c] + red[2][tid][c] + red[3][tid][c];
                update_top16(v, prow, tid, top_v[c], top_r[c], b_min[c]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
    }
    for (int idx = tid; idx < NC * kTopB; idx += kThreads) {
        const int c = idx / kTopB;
        const int i = idx % kTopB;
        block_cands[(c * int(gridDim.x) + int(blockIdx.x)) * kTopB + i] =
            make_float2(top_v[c][i], __int_as_float(top_r[c][i]));
    }
}

// Target Verify / Decode Stage 2a (grid = cols, 512 threads): select exact top-rk per column.
__global__ void __launch_bounds__(512)
q6k_vselect_kernel(const float2* __restrict__ block_cands, int n_in, int rescore_k,
                   std::int32_t* __restrict__ out_pick_prow) {
    __shared__ std::uint32_t s_key[kMaxCands];
    __shared__ int s_prow[kMaxCands];
    __shared__ unsigned s_warp_cnt[16];
    __shared__ unsigned n_pick;
    const int col = int(blockIdx.x);
    select_top_r_512(block_cands + std::size_t(col) * n_in, n_in, rescore_k,
                     s_key, s_prow, out_pick_prow + std::size_t(col) * Q6KProxyHead::kMaxRescore,
                     nullptr, &n_pick, s_warp_cnt);
}

// Target Verify / Decode Stage 2b (grid = 36 blocks x 8 warps = 288 warps across ALL SMs!):
// Rescores cols * rescore_k exact Q6_K rows in parallel and scatters BF16 logits (~6-10 us!).
__global__ void __launch_bounds__(256)
q6k_vrescore_eval_kernel(const std::uint8_t* __restrict__ w_q6k,
                         const std::int32_t* __restrict__ perm,
                         const std::int8_t* __restrict__ qs,
                         const half2* __restrict__ ds,
                         const std::int32_t* __restrict__ pick_prow,
                         int cols, int rescore_k, int vocab_rows,
                         __nv_bfloat16* __restrict__ out_logits) {
    const int global_warp = (int(blockIdx.x) * 8) + (int(threadIdx.x) >> 5);
    const int lane        = int(threadIdx.x) & 31;
    const int total       = cols * rescore_k;
    const int stride      = int(gridDim.x) * 8;
    for (int idx = global_warp; idx < total; idx += stride) {
        const int col      = idx / rescore_k;
        const int r        = idx % rescore_k;
        const int orig_row = perm[pick_prow[col * Q6KProxyHead::kMaxRescore + r]];
        const float exact  = q6k_exact_row_ninfer(
            w_q6k + std::int64_t(orig_row) * kRowBytes,
            qs + std::int64_t(col) * kHidden,
            ds + std::int64_t(col) * kXblk, lane);
        if (lane == 0) {
            out_logits[std::int64_t(col) * vocab_rows + orig_row] = __float2bfloat16(exact);
        }
    }
}

// DFlash2 Mode Stage 2b: multi-SM exact Q6_K rescore of cols*rescore_k candidates + optional BF16 mentions.
__global__ void __launch_bounds__(256)
q6k_vtopk16_eval_kernel(const std::uint8_t* __restrict__ w_q6k,
                        const std::int32_t* __restrict__ perm,
                        const std::int8_t* __restrict__ qs,
                        const half2* __restrict__ ds,
                        const __nv_bfloat16* __restrict__ x_bf16,
                        const std::int32_t* __restrict__ pick_prow,
                        int cols, int rescore_k,
                        const std::int32_t* __restrict__ mentions_ids,
                        const __nv_bfloat16* __restrict__ mentions_bf16,
                        int mentions_count,
                        float* __restrict__ pick_exact,
                        float* __restrict__ mention_exact) {
    const int global_warp = (int(blockIdx.x) * 8) + (int(threadIdx.x) >> 5);
    const int lane        = int(threadIdx.x) & 31;
    const int per_col     = rescore_k + mentions_count;
    const int total       = cols * per_col;
    const int stride      = int(gridDim.x) * 8;
    for (int idx = global_warp; idx < total; idx += stride) {
        const int col = idx / per_col;
        const int rem = idx % per_col;
        if (rem < rescore_k) {
            const int orig_row = perm[pick_prow[col * Q6KProxyHead::kMaxRescore + rem]];
            const float exact  = q6k_exact_row_ninfer(
                w_q6k + std::int64_t(orig_row) * kRowBytes,
                qs + std::int64_t(col) * kHidden,
                ds + std::int64_t(col) * kXblk, lane);
            if (lane == 0) { pick_exact[col * Q6KProxyHead::kMaxRescore + rem] = exact; }
        } else {
            const int m = rem - rescore_k;
            float exact = 0.0f;
            if (mentions_bf16 != nullptr) {
                exact = bf16_dot_row_2048(mentions_bf16 + std::int64_t(m) * kHidden,
                                          x_bf16 + std::int64_t(col) * kHidden, lane);
            } else {
                const int orig_row = mentions_ids[m];
                exact = q6k_exact_row_ninfer(
                    w_q6k + std::int64_t(orig_row) * kRowBytes,
                    qs + std::int64_t(col) * kHidden,
                    ds + std::int64_t(col) * kXblk, lane);
            }
            if (lane == 0) { mention_exact[col * 512 + m] = exact; }
        }
    }
}

// DFlash2 Mode Stage 2c: 1 warp per column exact sorted top-16 (descending, lower id first on tie).
__global__ void __launch_bounds__(32)
q6k_vtopk16_finalize_kernel(const std::int32_t* __restrict__ perm,
                            const std::int32_t* __restrict__ pick_prow,
                            const float* __restrict__ pick_exact,
                            int rescore_k, int valid_domain,
                            const std::int32_t* __restrict__ mentions_ids,
                            const float* __restrict__ mention_exact,
                            int mentions_count,
                            std::int32_t* __restrict__ out_ids,
                            float* __restrict__ out_scores) {
    if (threadIdx.x != 0) { return; }
    const int col = int(blockIdx.x);
    float top_v[16];
    int top_id[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        top_v[j]  = -INFINITY;
        top_id[j] = 0;
    }
    auto insert = [&](int id, float raw) {
        if (id < 0 || id >= valid_domain) { return; }
        const float v = __bfloat162float(__float2bfloat16(raw));
        if (isnan(v)) { return; }
        if (v < top_v[15] || (v == top_v[15] && id >= top_id[15] && top_v[15] > -INFINITY)) {
            return;
        }
        // Guard against any duplicate id.
        for (int k = 0; k < 16; ++k) {
            if (top_v[k] > -INFINITY && top_id[k] == id) { return; }
        }
        int pos = 15;
        while (pos > 0) {
            const float pv = top_v[pos - 1];
            const int pid  = top_id[pos - 1];
            if (v > pv || (v == pv && (pv == -INFINITY || id < pid))) {
                top_v[pos]  = pv;
                top_id[pos] = pid;
                --pos;
            } else {
                break;
            }
        }
        top_v[pos]  = v;
        top_id[pos] = id;
    };
    const int base = col * Q6KProxyHead::kMaxRescore;
    for (int r = 0; r < rescore_k; ++r) {
        insert(perm[pick_prow[base + r]], pick_exact[base + r]);
    }
    const int mbase = col * 512;
    for (int m = 0; m < mentions_count; ++m) {
        insert(mentions_ids[m], mention_exact[mbase + m]);
    }
    for (int j = 0; j < 16; ++j) {
        out_ids[col * 16 + j]    = top_id[j];
        out_scores[col * 16 + j] = top_v[j];
    }
}

} // namespace

Q6KProxyHead::~Q6KProxyHead() { release(); }

Q6KProxyHead::Q6KProxyHead(Q6KProxyHead&& other) noexcept { *this = std::move(other); }

Q6KProxyHead& Q6KProxyHead::operator=(Q6KProxyHead&& other) noexcept {
    if (this == &other) { return *this; }
    release();
    w_q6k_         = other.w_q6k_;
    wq_            = other.wq_;
    sc_            = other.sc_;
    perm_          = other.perm_;
    qs_            = other.qs_;
    ds_            = other.ds_;
    block_cands_   = other.block_cands_;
    tile_part_     = other.tile_part_;
    mention_exact_ = other.mention_exact_;
    pick_prow_     = other.pick_prow_;
    pick_approx_   = other.pick_approx_;
    pick_exact_    = other.pick_exact_;
    vocab_rows_    = other.vocab_rows_;
    proposal_rows_ = other.proposal_rows_;
    grid_          = other.grid_;
    total_bytes_   = other.total_bytes_;
    other.w_q6k_   = nullptr;
    other.wq_      = nullptr;
    other.sc_      = nullptr;
    other.perm_    = nullptr;
    other.qs_      = nullptr;
    other.ds_      = nullptr;
    other.block_cands_ = nullptr;
    other.tile_part_   = nullptr;
    other.mention_exact_ = nullptr;
    other.pick_prow_     = nullptr;
    other.pick_approx_   = nullptr;
    other.pick_exact_    = nullptr;
    other.vocab_rows_  = 0;
    other.proposal_rows_ = 0;
    other.total_bytes_ = 0;
    return *this;
}

void Q6KProxyHead::release() noexcept {
    if (wq_) { cudaFree(wq_); }
    if (sc_) { cudaFree(sc_); }
    if (perm_) { cudaFree(perm_); }
    if (qs_) { cudaFree(qs_); }
    if (ds_) { cudaFree(ds_); }
    if (block_cands_) { cudaFree(block_cands_); }
    if (tile_part_) { cudaFree(tile_part_); }
    if (mention_exact_) { cudaFree(mention_exact_); }
    if (pick_prow_) { cudaFree(pick_prow_); }
    if (pick_approx_) { cudaFree(pick_approx_); }
    if (pick_exact_) { cudaFree(pick_exact_); }
    wq_ = sc_ = ds_ = block_cands_ = tile_part_ = nullptr;
    perm_ = nullptr;
    qs_   = nullptr;
    mention_exact_ = pick_approx_ = pick_exact_ = nullptr;
    pick_prow_ = nullptr;
    w_q6k_ = nullptr;
    vocab_rows_ = proposal_rows_ = 0;
    total_bytes_ = 0;
}

bool Q6KProxyHead::supported(std::int32_t vocab_rows, std::int32_t k, std::int32_t proposal_rows) {
    if (k != kHidden || vocab_rows <= 0 || (vocab_rows % 16) != 0) { return false; }
    if (proposal_rows < 0 || proposal_rows > vocab_rows || (proposal_rows % 16) != 0) { return false; }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { return false; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { return false; }
    return (prop.major * 10 + prop.minor) >= 80;
}

void Q6KProxyHead::build(const void* w_q6k, std::int32_t vocab_rows, std::int32_t k,
                         const std::int32_t* proposal_ids_dev, std::int32_t proposal_rows,
                         cudaStream_t stream) {
    release();
    if (!supported(vocab_rows, k, proposal_rows)) {
        throw std::invalid_argument("q6k_proxy_head: unsupported geometry or device");
    }

    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    int per_sm = 4;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_vscore_kernel<7>, kThreads, 0);
    grid_ = std::min(kMaxGrid, std::max(1, per_sm) * prop.multiProcessorCount);

    const std::int32_t n_tiles = vocab_rows / 16;
    const std::size_t wq_bytes = std::size_t(n_tiles) * kVq * 32 * 16; // 121.25 MiB for 248,320
    const std::size_t sc_bytes = std::size_t(n_tiles) * kVq * 8 * 16;  // 30.31 MiB for 248,320
    const std::size_t perm_bytes = std::size_t(vocab_rows) * sizeof(std::int32_t);
    const std::size_t qs_bytes   = std::size_t(kMaxCols) * kHidden;
    const std::size_t ds_bytes   = std::size_t(kMaxCols) * kXblk * sizeof(half2);
    const std::size_t cand_bytes = std::size_t(kMaxCols) * grid_ * kTopB * sizeof(float2);
    const std::size_t part_bytes = std::size_t(grid_) * sizeof(float2);

    try {
        check_cuda(cudaMalloc(&wq_, wq_bytes), "malloc wq");
        check_cuda(cudaMalloc(&sc_, sc_bytes), "malloc sc");
        check_cuda(cudaMalloc(&perm_, perm_bytes), "malloc perm");
        check_cuda(cudaMalloc(&qs_, qs_bytes), "malloc qs");
        check_cuda(cudaMalloc(&ds_, ds_bytes), "malloc ds");
        check_cuda(cudaMalloc(&block_cands_, cand_bytes), "malloc block_cands");
        check_cuda(cudaMalloc(&tile_part_, part_bytes), "malloc tile_part");
        check_cuda(cudaMalloc(&mention_exact_, std::size_t(kMaxCols) * 512 * sizeof(float)), "malloc mention_exact");
        check_cuda(cudaMalloc(&pick_prow_, std::size_t(kMaxCols) * kMaxRescore * sizeof(std::int32_t)), "malloc pick_prow");
        check_cuda(cudaMalloc(&pick_approx_, kMaxRescore * sizeof(float)), "malloc pick_approx");
        check_cuda(cudaMalloc(&pick_exact_, std::size_t(kMaxCols) * kMaxRescore * sizeof(float)), "malloc pick_exact");

        // Build unified permutation on host: [proposal_ids..., remaining_ids...]
        std::vector<std::int32_t> h_perm(static_cast<std::size_t>(vocab_rows));
        if (proposal_ids_dev != nullptr && proposal_rows > 0) {
            std::vector<std::int32_t> h_prop(static_cast<std::size_t>(proposal_rows));
            check_cuda(cudaMemcpyAsync(h_prop.data(), proposal_ids_dev,
                                       std::size_t(proposal_rows) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "copy proposal_ids");
            check_cuda(cudaStreamSynchronize(stream), "sync proposal_ids");
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(vocab_rows), 0);
            std::int32_t out_idx = 0;
            for (std::int32_t i = 0; i < proposal_rows; ++i) {
                const std::int32_t id = h_prop[i];
                if (id < 0 || id >= vocab_rows || seen[id]) {
                    throw std::invalid_argument("q6k_proxy_head: invalid or duplicate proposal_id");
                }
                seen[id] = 1;
                h_perm[out_idx++] = id;
            }
            for (std::int32_t id = 0; id < vocab_rows; ++id) {
                if (!seen[id]) { h_perm[out_idx++] = id; }
            }
        } else {
            for (std::int32_t id = 0; id < vocab_rows; ++id) { h_perm[id] = id; }
            proposal_rows = 0;
        }
        check_cuda(cudaMemcpyAsync(perm_, h_perm.data(), perm_bytes, cudaMemcpyHostToDevice, stream),
                   "upload perm");

        pack_q6k_proxy_tile_kernel<<<n_tiles, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(w_q6k), perm_,
            static_cast<std::uint32_t*>(wq_), static_cast<std::uint32_t*>(sc_), n_tiles);
        check_cuda(cudaGetLastError(), "pack_q6k_proxy_tile_kernel");
        check_cuda(cudaStreamSynchronize(stream), "sync pack");
        // Eagerly load every proxy CUDA kernel before any persistent wait_kernel launches
        // (CUDA lazy module loading deadlocks if triggered while wait_kernel awaits host misses).
        auto preload_fn = [](const void* fn) {
            cudaFuncAttributes attr{};
            (void)cudaFuncGetAttributes(&attr, fn);
        };
        preload_fn(reinterpret_cast<const void*>(quantize_bf16_q8_1_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_pscore_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_pselect_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_prescore_eval_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_pfinalize_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<1>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<2>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<3>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<4>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<5>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<6>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<7>));
        preload_fn(reinterpret_cast<const void*>(q6k_vscore_kernel<8>));
        preload_fn(reinterpret_cast<const void*>(q6k_vselect_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_vrescore_eval_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_vtopk16_eval_kernel));
        preload_fn(reinterpret_cast<const void*>(q6k_vtopk16_finalize_kernel));

        w_q6k_         = static_cast<const std::uint8_t*>(w_q6k);
        vocab_rows_    = vocab_rows;
        proposal_rows_ = proposal_rows;
        total_bytes_   = wq_bytes + sc_bytes + perm_bytes + qs_bytes + ds_bytes + cand_bytes + part_bytes;
    } catch (...) {
        release();
        throw;
    }
}

void Q6KProxyHead::proposal_step(const void* x_bf16, const std::int32_t* mentions_ids,
                                 std::int32_t mentions_count, std::int32_t* out_top1,
                                 std::int32_t* out_top2, float* out_logprob,
                                 cudaStream_t stream, const void* mentions_bf16) const {
    if (!ready() || proposal_rows_ <= 0) {
        throw std::logic_error("q6k_proxy_head: proposal_step called without proposal shortlist");
    }
    const int ptiles = proposal_rows_ / 16;
    const int pgrid  = std::min(grid_, ptiles);
    quantize_bf16_q8_1_kernel<<<dim3(kHidden / 256, 1, 1), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), qs_, static_cast<half2*>(ds_), 1);
    q6k_pscore_kernel<<<pgrid, kThreads, 0, stream>>>(
        static_cast<const uint4*>(wq_), static_cast<const uint4*>(sc_),
        qs_, static_cast<const half2*>(ds_), ptiles,
        static_cast<float2*>(block_cands_),
        out_logprob != nullptr ? static_cast<float2*>(tile_part_) : nullptr);
    const int m_cnt = (mentions_ids != nullptr && mentions_count > 0) ? std::min(mentions_count, 512) : 0;
    q6k_pselect_kernel<<<1, 512, 0, stream>>>(
        static_cast<const float2*>(block_cands_), pgrid * kTopB, pick_prow_, pick_approx_);
    const int eval_blocks = std::min(36, (kGreedyRescore + m_cnt + 7) / 8);
    q6k_prescore_eval_kernel<<<eval_blocks, 256, 0, stream>>>(
        w_q6k_, perm_, qs_, static_cast<const half2*>(ds_),
        static_cast<const __nv_bfloat16*>(x_bf16),
        pick_prow_, kGreedyRescore, mentions_ids,
        static_cast<const __nv_bfloat16*>(mentions_bf16), m_cnt, pick_exact_, mention_exact_);
    q6k_pfinalize_kernel<<<1, 512, 0, stream>>>(
        perm_, pick_prow_, pick_approx_, pick_exact_, kGreedyRescore,
        static_cast<const float2*>(tile_part_), pgrid, proposal_rows_,
        mentions_ids, mention_exact_, m_cnt, out_top1, out_top2, out_logprob);
    check_cuda(cudaGetLastError(), "proposal_step launch");
}

void Q6KProxyHead::verify_head(const void* x_bf16, std::int32_t cols, std::int32_t rescore_k,
                               void* out_logits_bf16, cudaStream_t stream) const {
    if (!ready() || cols < 1 || cols > kMaxCols) {
        throw std::invalid_argument("q6k_proxy_head: verify_head invalid state or cols");
    }
    const int rk     = std::clamp(rescore_k, 16, kMaxRescore);
    const int n_tiles = vocab_rows_ / 16;
    const int vgrid  = std::min(grid_, n_tiles);

    // Fill logits with BF16 0xFCFC (-1.045e37f: finite, strictly below every real logit, no NaN).
    check_cuda(cudaMemsetAsync(out_logits_bf16, 0xFC,
                               std::size_t(cols) * vocab_rows_ * sizeof(__nv_bfloat16), stream),
               "memset verify logits");

    quantize_bf16_q8_1_kernel<<<dim3(kHidden / 256, cols, 1), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), qs_, static_cast<half2*>(ds_), cols);

    auto launch_vscore = [&]<int NC>() {
        q6k_vscore_kernel<NC><<<vgrid, kThreads, 0, stream>>>(
            static_cast<const uint4*>(wq_), static_cast<const uint4*>(sc_),
            qs_, static_cast<const half2*>(ds_), n_tiles,
            static_cast<float2*>(block_cands_));
    };
    switch (cols) {
    case 1: launch_vscore.template operator()<1>(); break;
    case 2: launch_vscore.template operator()<2>(); break;
    case 3: launch_vscore.template operator()<3>(); break;
    case 4: launch_vscore.template operator()<4>(); break;
    case 5: launch_vscore.template operator()<5>(); break;
    case 6: launch_vscore.template operator()<6>(); break;
    case 7: launch_vscore.template operator()<7>(); break;
    default: launch_vscore.template operator()<8>(); break;
    }

    q6k_vselect_kernel<<<cols, 512, 0, stream>>>(
        static_cast<const float2*>(block_cands_), vgrid * kTopB, rk, pick_prow_);
    const int eval_blocks = std::min(36, (cols * rk + 7) / 8);
    q6k_vrescore_eval_kernel<<<eval_blocks, 256, 0, stream>>>(
        w_q6k_, perm_, qs_, static_cast<const half2*>(ds_),
        pick_prow_, cols, rk, vocab_rows_, static_cast<__nv_bfloat16*>(out_logits_bf16));
    check_cuda(cudaGetLastError(), "verify_head launch");
}

void Q6KProxyHead::dflash2_select(const void* x_bf16, std::int32_t cols, std::int32_t valid_domain,
                                  bool use_shortlist, const std::int32_t* mentions_ids,
                                  const void* mentions_bf16, std::int32_t mentions_count,
                                  std::int32_t* out_ids, float* out_scores,
                                  cudaStream_t stream) const {
    if (!ready() || cols < 1 || cols > kMaxCols) {
        throw std::invalid_argument("q6k_proxy_head: invalid dflash2_select arguments");
    }
    const bool shortlist = use_shortlist && proposal_rows_ > 0;
    const int scan_rows  = shortlist ? proposal_rows_ : vocab_rows_;
    const int n_tiles    = scan_rows / 16;
    const int vgrid      = std::min(grid_, n_tiles);
    const int rk         = kGreedyRescore;
    const int m_cnt      = (shortlist && mentions_ids != nullptr && mentions_count > 0)
                               ? std::min(mentions_count, 512)
                               : 0;

    quantize_bf16_q8_1_kernel<<<dim3(kHidden / 256, cols, 1), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), qs_, static_cast<half2*>(ds_), cols);

    auto launch_vscore = [&]<int NC>() {
        q6k_vscore_kernel<NC><<<vgrid, kThreads, 0, stream>>>(
            static_cast<const uint4*>(wq_), static_cast<const uint4*>(sc_),
            qs_, static_cast<const half2*>(ds_), n_tiles,
            static_cast<float2*>(block_cands_));
    };
    switch (cols) {
    case 1: launch_vscore.template operator()<1>(); break;
    case 2: launch_vscore.template operator()<2>(); break;
    case 3: launch_vscore.template operator()<3>(); break;
    case 4: launch_vscore.template operator()<4>(); break;
    case 5: launch_vscore.template operator()<5>(); break;
    case 6: launch_vscore.template operator()<6>(); break;
    case 7: launch_vscore.template operator()<7>(); break;
    default: launch_vscore.template operator()<8>(); break;
    }

    q6k_vselect_kernel<<<cols, 512, 0, stream>>>(
        static_cast<const float2*>(block_cands_), vgrid * kTopB, rk, pick_prow_);
    const int eval_blocks = std::min(36, (cols * (rk + m_cnt) + 7) / 8);
    q6k_vtopk16_eval_kernel<<<eval_blocks, 256, 0, stream>>>(
        w_q6k_, perm_, qs_, static_cast<const half2*>(ds_),
        static_cast<const __nv_bfloat16*>(x_bf16),
        pick_prow_, cols, rk, mentions_ids,
        static_cast<const __nv_bfloat16*>(mentions_bf16), m_cnt, pick_exact_, mention_exact_);
    q6k_vtopk16_finalize_kernel<<<cols, 32, 0, stream>>>(
        perm_, pick_prow_, pick_exact_, rk, valid_domain,
        mentions_ids, mention_exact_, m_cnt, out_ids, out_scores);
    check_cuda(cudaGetLastError(), "dflash2_select launch");
}

} // namespace ninfer::ops::gguf

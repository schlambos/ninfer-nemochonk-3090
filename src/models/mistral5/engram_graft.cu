// Engram graft residual injection for Mistral 5's three-stream mHC residual.
//
// Ported unchanged in substance from basalt PR #3932 (Orolol, MIT)
// `src/models/mistral5/kernels/engram_graft.cu`; only the namespace and the stream type changed.

#include "models/mistral5/engram_graft.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

constexpr int kEngThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, m); }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = v; }
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kEngThreads / 32; ++i) { r += red[i]; }
    __syncthreads();
    return r;
}

__global__ void engram_graft_kernel(const float* __restrict__ kv, const float* __restrict__ gate_w,
                                    const float* __restrict__ keep, int width, float rms_eps, float tau,
                                    float alpha, float s0, float s1, float s2, float* __restrict__ streams,
                                    float* __restrict__ gates, float* __restrict__ debug_h,
                                    float* __restrict__ debug_h_post) {
    const int r     = (int) (blockIdx.x / kEngramStreams);
    const int c     = (int) (blockIdx.x % kEngramStreams);
    if (gates && c == kEngramStreams - 1) { gates[r] = 0.f; }
    const float smask = c == 0 ? s0 : (c == 1 ? s1 : s2);
    if (smask == 0.f || alpha == 0.f) { return; }
    const float kp = keep ? keep[r] : 1.f;
    if (kp == 0.f) { return; }

    __shared__ float red[kEngThreads / 32];
    const float* kvt = kv + (size_t) r * (kEngramStreams + 1) * width;
    const float* key = kvt + (size_t) c * width;
    const float* val = kvt + (size_t) kEngramStreams * width;
    const float* gw  = gate_w + (size_t) c * width;
    float* x         = streams + ((size_t) r * kEngramStreams + c) * width;
    if (debug_h && c == kEngramStreams - 1) {
        for (int i = threadIdx.x; i < width; i += kEngThreads) {
            debug_h[(size_t) r * width + i] = x[i];
            if (debug_h_post) { debug_h_post[(size_t) r * width + i] = x[i]; }
        }
    }

    const int n4 = width >> 2;
    float xx = 0.f, kk = 0.f, xkg = 0.f;
    for (int i = threadIdx.x; i < n4; i += kEngThreads) {
        const float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 b = reinterpret_cast<const float4*>(key)[i];
        const float4 g = reinterpret_cast<const float4*>(gw)[i];
        xx  = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, xx))));
        kk  = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, kk))));
        xkg = fmaf(a.x * b.x, g.x, fmaf(a.y * b.y, g.y, fmaf(a.z * b.z, g.z, fmaf(a.w * b.w, g.w, xkg))));
    }
    xx  = block_sum(xx, red);
    kk  = block_sum(kk, red);
    xkg = block_sum(xkg, red);

    const float rx  = rsqrtf(xx / (float) width + rms_eps);
    const float rk  = rsqrtf(kk / (float) width + rms_eps);
    const float dot = xkg * rx * rk * rsqrtf((float) width);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float g         = 1.f / (1.f + expf(-copysignf(mag, dot)));
    if (tau > 0.f) { g = fmaxf(0.f, g - tau); }
    const float scale = g * smask * kp * alpha;
    if (gates && c == kEngramStreams - 1) { gates[r] = g; }
    if (scale == 0.f) { return; }

    for (int i = threadIdx.x; i < n4; i += kEngThreads) {
        float4 a       = reinterpret_cast<const float4*>(x)[i];
        const float4 v = reinterpret_cast<const float4*>(val)[i];
        a.x = fmaf(v.x, scale, a.x);
        a.y = fmaf(v.y, scale, a.y);
        a.z = fmaf(v.z, scale, a.z);
        a.w = fmaf(v.w, scale, a.w);
        reinterpret_cast<float4*>(x)[i] = a;
    }
    __syncthreads(); // the post dump reads elements other threads wrote
    if (debug_h_post && c == kEngramStreams - 1) {
        for (int i = threadIdx.x; i < width; i += kEngThreads) {
            debug_h_post[(size_t) r * width + i] = x[i];
        }
    }
}

} // namespace

void engram_graft_apply(const float* kv, const float* gate_w, const float* keep, int rows, int width,
                        float rms_eps, float tau, float alpha, float s0, float s1, float s2,
                        float* streams, float* gates, float* debug_h, float* debug_h_post,
                        cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (width <= 0 || (width & 3) != 0) {
        throw std::invalid_argument("mistral5 engram_graft_apply: width must be a positive multiple of 4");
    }
    engram_graft_kernel<<<(unsigned) (rows * kEngramStreams), kEngThreads, 0, stream>>>(
        kv, gate_w, keep, width, rms_eps, tau, alpha, s0, s1, s2, streams, gates, debug_h,
        debug_h_post);
    if (!stream) { cudaStreamSynchronize(nullptr); }
}


// ---------------------------------------------------------------------------
// CUDA-graph graft kernels (this sprint, engine work): GPU hash, VRAM-cache
// gather/dequant and cache fill. No donor ships a graph-safe CUDA version for
// this engine; the maths below replicates the CPU oracle bit-for-bit (the
// host float_to_half algorithm, the rolling XOR-multiply-prime hash and the
// SplitMix64 bucket shuffle are copied exactly, integer op for integer op).
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ std::uint16_t half_from_float_dev(float value) {
    const std::uint32_t x = __float_as_uint(value);
    const std::uint32_t sign = (x & 0x80000000U) >> 16;
    int exponent             = int((x >> 23) & 0xffU) - 127 + 15;
    std::uint32_t mantissa   = x & 0x7fffffU;
    if (exponent >= 31) { return std::uint16_t(sign | 0x7c00U); }
    if (exponent <= 0) {
        if (exponent < -10) { return std::uint16_t(sign); }
        mantissa |= 0x800000U;
        const std::uint32_t shift = std::uint32_t(14 - exponent);
        const std::uint32_t add   = ((1U << (shift - 1)) - 1U) + ((mantissa >> shift) & 1U);
        return std::uint16_t(sign | ((mantissa + add) >> shift));
    }
    const std::uint32_t add = 0xfffU + ((mantissa >> 13) & 1U);
    return std::uint16_t(sign | (std::uint32_t(exponent) << 10) | ((mantissa + add) >> 13));
}

__device__ __forceinline__ float e8m0_scale_dev(std::uint8_t u) {
    if (u == 0 || u == 255) { return 0.0F; }
    return ldexpf(1.0F, int(u) - 127);
}

__device__ __forceinline__ std::uint32_t cache_slot_dev(std::int32_t row, std::uint32_t slots) {
    const std::uint32_t h = std::uint32_t(row) * 2654435761U;
    return std::uint32_t((std::uint64_t(h) * slots) >> 32);
}

__device__ __forceinline__ std::int32_t shuffle_dev(std::int32_t row_id, std::uint32_t offset,
                                                    std::uint32_t prime, std::uint64_t seed,
                                                    int slot, int col) {
    if (prime <= 1U) { return row_id; }
    const std::uint64_t r = std::uint64_t(std::uint32_t(row_id) - offset);
    std::uint64_t x = r + 0x9E3779B97F4A7C15ULL *
                              (seed * 64ULL + std::uint64_t(std::uint32_t(slot)) * 24ULL +
                               std::uint64_t(std::uint32_t(col)) + 1ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return std::int32_t(offset + std::uint32_t(x % std::uint64_t(prime)));
}

// One thread per row: the rolling hash is sequential in the gram order, exactly as on host.
__global__ void engram_hash_kernel(const std::int32_t* __restrict__ suffix,
                                   const float* __restrict__ keep,
                                   const std::int32_t* __restrict__ token_map, int token_map_size,
                                   const std::uint64_t* __restrict__ mult,
                                   const std::uint32_t* __restrict__ primes,
                                   const std::uint32_t* __restrict__ offsets, std::int32_t pad,
                                   int shuffled, std::uint64_t seed, int slot,
                                   std::int32_t* __restrict__ out_rows) {
    const int r = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (keep && keep[r] == 0.0F) {
        for (int c = 0; c < 24; ++c) { out_rows[r * 24 + c] = -1; }
        return;
    }
    const auto cid = [&](std::int32_t id) -> std::int32_t {
        if (id < 0 || id >= token_map_size) { return -1; }
        return token_map[id];
    };
    std::uint64_t toks[4];
    bool blocked = false;
    for (int t = 0; t < 4; ++t) {
        const std::int32_t c = cid(suffix[r * 4 + t]); // suffix is newest-first
        blocked              = blocked || (c < 0);
        toks[t]              = std::uint64_t(blocked ? pad : c);
    }
    std::uint64_t rolling = toks[0] * mult[0];
    for (int o = 1; o < 4; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < 8; ++h) {
            const int col          = (o - 1) * 8 + h;
            const std::uint32_t pr = primes[col];
            std::int32_t rid       = std::int32_t((pr ? std::uint32_t(rolling % std::uint64_t(pr)) : 0U) +
                                                  offsets[col]);
            if (shuffled) { rid = shuffle_dev(rid, offsets[col], pr, seed, slot, col); }
            out_rows[r * 24 + col] = rid;
        }
    }
}

// One block per (row, column): 256 threads dequantise one table row from the cache.
__global__ void engram_gather_kernel(const std::uint8_t* __restrict__ cache_data,
                                     const std::int32_t* __restrict__ cache_tags, std::uint32_t slots,
                                     const std::int32_t* __restrict__ row_ids,
                                     const float* __restrict__ keep, const float* __restrict__ lut,
                                     std::uint32_t n_rows, int n_cols,
                                     std::uint16_t* __restrict__ out_rows,
                                     std::uint32_t* __restrict__ miss_count,
                                     std::int32_t* __restrict__ miss_list, int miss_capacity) {
    const int pair  = int(blockIdx.x);
    const int r     = pair / n_cols;
    const int c     = pair % n_cols;
    const int j     = int(threadIdx.x); // 0..255 = head_dim
    std::uint16_t* out = out_rows + (std::size_t(r) * n_cols + c) * 256 + j;
    const std::int32_t row_id = row_ids[r * n_cols + c];
    if ((keep && keep[r] == 0.0F) || row_id < 0 || std::uint32_t(row_id) >= n_rows) {
        *out = 0;
        return;
    }
    const std::uint32_t slot = cache_slot_dev(row_id, slots);
    if (cache_tags[slot] != row_id) {
        *out = 0;
        if (j == 0) {
            const std::uint32_t at = atomicAdd(miss_count, 1U);
            if (int(at) < miss_capacity) {
                miss_list[at] = row_id;
                miss_list[miss_capacity + int(at)] = r * n_cols + c;
            }
        }
        return;
    }
    const std::uint8_t* raw   = cache_data + std::size_t(slot) * 264;
    const float scale         = e8m0_scale_dev(raw[256 + (j >> 5)]);
    *out                      = half_from_float_dev(lut[raw[j]] * scale);
}

__global__ void engram_fill_kernel(const std::uint8_t* __restrict__ codes,
                                   const std::uint8_t* __restrict__ scales,
                                   const std::int32_t* __restrict__ row_ids, int head_dim,
                                   std::uint8_t* __restrict__ cache_data,
                                   std::int32_t* __restrict__ cache_tags, std::uint32_t slots) {
    const int i   = int(blockIdx.x);
    const int j   = int(threadIdx.x);
    const std::int32_t row_id = row_ids[i];
    if (row_id < 0) { return; }
    const std::uint32_t slot = cache_slot_dev(row_id, slots);
    std::uint8_t* raw        = cache_data + std::size_t(slot) * 264;
    raw[j]                   = codes[std::size_t(i) * head_dim + j];
    if (j < head_dim / 32) { raw[256 + j] = scales[std::size_t(i) * (head_dim / 32) + j]; }
    __threadfence();
    __syncthreads();
    if (j == 0) { cache_tags[slot] = row_id; }
}

__global__ void engram_cache_row_kernel(const std::uint8_t* __restrict__ cache_data,
                                        const std::int32_t* __restrict__ cache_tags,
                                        std::uint32_t slots, std::int32_t row_id,
                                        const float* __restrict__ lut,
                                        std::uint16_t* __restrict__ out_bits,
                                        std::uint32_t* __restrict__ miss_count) {
    const int j = int(threadIdx.x);
    const std::uint32_t slot = cache_slot_dev(row_id, slots);
    if (cache_tags[slot] != row_id) {
        out_bits[j] = 0;
        if (j == 0) { *miss_count = 1U; }
        return;
    }
    if (j == 0) { *miss_count = 0U; }
    const std::uint8_t* raw = cache_data + std::size_t(slot) * 264;
    const float scale       = e8m0_scale_dev(raw[256 + (j >> 5)]);
    out_bits[j]             = half_from_float_dev(lut[raw[j]] * scale);
}

} // namespace

void engram_hash_gpu(const std::int32_t* suffix, const float* keep, const std::int32_t* token_map,
                     int token_map_size, const std::uint64_t* mult, const std::uint32_t* primes,
                     const std::uint32_t* offsets, std::int32_t pad, int shuffled,
                     std::uint64_t seed, int slot, int rows, std::int32_t* out_rows,
                     cudaStream_t stream) {
    if (rows <= 0) { return; }
    engram_hash_kernel<<<(unsigned)rows, 1, 0, stream>>>(suffix, keep, token_map, token_map_size,
                                                         mult, primes, offsets, pad, shuffled, seed,
                                                         slot, out_rows);
}

void engram_gather_gpu(const std::uint8_t* cache_data, const std::int32_t* cache_tags,
                       std::uint32_t slots, const std::int32_t* row_ids, const float* keep,
                       const float* lut, std::uint32_t n_rows, int rows, int n_cols, int head_dim,
                       std::uint16_t* out_rows, std::uint32_t* miss_count, std::int32_t* miss_list,
                       int miss_capacity, cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (head_dim != 256) { throw std::invalid_argument("engram gather: head_dim must be 256"); }
    engram_gather_kernel<<<(unsigned)(rows * n_cols), 256, 0, stream>>>(
        cache_data, cache_tags, slots, row_ids, keep, lut, n_rows, n_cols, out_rows, miss_count,
        miss_list, miss_capacity);
}

void engram_fill_gpu(const std::uint8_t* codes, const std::uint8_t* scales,
                     const std::int32_t* row_ids, int count, int head_dim, std::uint8_t* cache_data,
                     std::int32_t* cache_tags, std::uint32_t slots, cudaStream_t stream) {
    if (count <= 0) { return; }
    engram_fill_kernel<<<(unsigned)count, 256, 0, stream>>>(codes, scales, row_ids, head_dim,
                                                            cache_data, cache_tags, slots);
}

void engram_cache_row_gpu(const std::uint8_t* cache_data, const std::int32_t* cache_tags,
                          std::uint32_t slots, std::int32_t row_id, const float* lut, int head_dim,
                          std::uint16_t* out_bits, std::uint32_t* miss_count, cudaStream_t stream) {
    if (head_dim != 256) { throw std::invalid_argument("engram cache row: head_dim must be 256"); }
    engram_cache_row_kernel<<<1, 256, 0, stream>>>(cache_data, cache_tags, slots, row_id, lut,
                                                   out_bits, miss_count);
}

} // namespace ninfer::models::mistral5

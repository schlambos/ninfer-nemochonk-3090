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

} // namespace ninfer::models::mistral5

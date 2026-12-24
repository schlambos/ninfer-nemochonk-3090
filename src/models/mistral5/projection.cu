// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::mistral5::kernels {
namespace {

// A warp's rows, a load's columns (upstream PRs #1018, #1021; n==1 uses project_1_fast_kernel).
constexpr int kWarpRows = 2, kChunk = 256;
constexpr int kFastWarps = 4; // 4 warps x 1 row/warp = 4 rows/block for N=1 decode
// The most input bytes a block stages in shared memory (the limit without an opt-in).
constexpr std::size_t kStagedBytes = 48 << 10;

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A product's BF16 store; with relu2 it is relu2() of the rounded value, the shared MLPs'
// activation (activation.h, not the routed experts' expert_relu2) -- bit for bit the value
// activate_kernel (kernels.cu) would rewrite the plain store with.
__device__ __forceinline__ B stored(const Projection& part, float z) {
    const B v = __float2bfloat16_rn(z);
    return part.relu2 ? __float2bfloat16_rn(relu2(__bfloat162float(v))) : v;
}

__device__ __forceinline__ float q6_eval16(const unsigned* w, const unsigned short* sc,
                                           const B* __restrict__ x, int blocks32, int s, int l) {
    const int b32      = s * 16 + (l >> 1);
    const unsigned* rp = w + s * 96 + l * 3;
    const unsigned p0 = __ldcs(&rp[0]), p1 = __ldcs(&rp[1]), p2 = __ldcs(&rp[2]);
    const unsigned g0 = (p0 & 0x3fu) | ((p0 >> 6 & 0x3fu) << 8) |
                        ((p0 >> 12 & 0x3fu) << 16) | ((p0 >> 18 & 0x3fu) << 24);
    const unsigned t1 = __funnelshift_r(p0, p1, 24);
    const unsigned g1 = (t1 & 0x3fu) | ((t1 >> 6 & 0x3fu) << 8) |
                        ((t1 >> 12 & 0x3fu) << 16) | ((t1 >> 18 & 0x3fu) << 24);
    const unsigned t2 = __funnelshift_r(p1, p2, 16);
    const unsigned g2 = (t2 & 0x3fu) | ((t2 >> 6 & 0x3fu) << 8) |
                        ((t2 >> 12 & 0x3fu) << 16) | ((t2 >> 18 & 0x3fu) << 24);
    const unsigned t3 = p2 >> 8;
    const unsigned g3 = (t3 & 0x3fu) | ((t3 >> 6 & 0x3fu) << 8) |
                        ((t3 >> 12 & 0x3fu) << 16) | ((t3 >> 18 & 0x3fu) << 24);
    const float ws  = __half2float(__ushort_as_half(__ldcs(&sc[b32])));
    const uint4* vp = reinterpret_cast<const uint4*>(x) + s * 64 + l * 2;
    const uint4 x0  = __ldg(&vp[0]);
    const uint4 x1  = __ldg(&vp[1]);
    const float2 a = pair_of(x0.x), b = pair_of(x0.y), c = pair_of(x0.z), d = pair_of(x0.w);
    const float2 e = pair_of(x1.x), f = pair_of(x1.y), g = pair_of(x1.z), h = pair_of(x1.w);
    const unsigned gs[4] = {g0, g1, g2, g3};
    const float xf[16]   = {a.x,a.y,b.x,b.y,c.x,c.y,d.x,d.y,e.x,e.y,f.x,f.y,g.x,g.y,h.x,h.y};
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dot = fmaf(float(int((gs[i]) & 63u) - 31), xf[i * 4 + 0], dot);
        dot = fmaf(float(int((gs[i] >> 8) & 63u) - 31), xf[i * 4 + 1], dot);
        dot = fmaf(float(int((gs[i] >> 16) & 63u) - 31), xf[i * 4 + 2], dot);
        dot = fmaf(float(int((gs[i] >> 24) & 63u) - 31), xf[i * 4 + 3], dot);
    }
    (void)blocks32;
    return dot * ws;
}

// Fast 1-token row dot: 1 warp per row, 4 warps per block, streaming weight loads.
// Contiguous 3-word Q6 loads avoid cross-lane shuffle overlap; Q8 uses uint4 for cols % 512 == 0.
template <bool Mxfp8>
__global__ void __launch_bounds__(kFastWarps * 32)
    project_1_fast_kernel(Parts parts, const B* __restrict__ x, int cols) {
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kFastWarps - 1) / kFastWarps) {
        tile -= (parts.at[which++].rows + kFastWarps - 1) / kFastWarps;
    }
    const Projection& part = parts.at[which];
    const int lane         = threadIdx.x & 31;
    const int warp         = threadIdx.x >> 5;
    const int row          = tile * kFastWarps + warp;
    if (row >= part.rows) { return; }

    float sum = 0.0f;
    if (part.weights.bits == 8) {
        const int blocks32 = cols / 32;
        const auto* w      = static_cast<const unsigned char*>(part.weights.data) +
                             std::int64_t(row) * cols;
        const auto* sc     = static_cast<const unsigned short*>(part.weights.scales) +
                             std::int64_t(row) * blocks32;
        if (cols % 512 == 0) {
            const int steps = cols / 512;
            for (int s = 0; s < steps; ++s) {
                const int b32   = s * 16 + (lane >> 1);
                const uint4* vp = reinterpret_cast<const uint4*>(x) + s * 64 + lane * 2;
                const uint4 x0  = __ldg(&vp[0]);
                const uint4 x1  = __ldg(&vp[1]);
                const uint4 wv  = __ldcs(reinterpret_cast<const uint4*>(w) + s * 32 + lane);
                const float ws  = __half2float(__ushort_as_half(__ldcs(&sc[b32])));
                const signed char* bs = reinterpret_cast<const signed char*>(&wv);
                const float2 a = pair_of(x0.x), b = pair_of(x0.y), c = pair_of(x0.z), d = pair_of(x0.w);
                const float2 e = pair_of(x1.x), f = pair_of(x1.y), g = pair_of(x1.z), h = pair_of(x1.w);
                float dot = fmaf(float(bs[0]), a.x, 0.f);
                dot = fmaf(float(bs[1]), a.y, dot); dot = fmaf(float(bs[2]), b.x, dot); dot = fmaf(float(bs[3]), b.y, dot);
                dot = fmaf(float(bs[4]), c.x, dot); dot = fmaf(float(bs[5]), c.y, dot); dot = fmaf(float(bs[6]), d.x, dot);
                dot = fmaf(float(bs[7]), d.y, dot); dot = fmaf(float(bs[8]), e.x, dot); dot = fmaf(float(bs[9]), e.y, dot);
                dot = fmaf(float(bs[10]), f.x, dot); dot = fmaf(float(bs[11]), f.y, dot); dot = fmaf(float(bs[12]), g.x, dot);
                dot = fmaf(float(bs[13]), g.y, dot); dot = fmaf(float(bs[14]), h.x, dot); dot = fmaf(float(bs[15]), h.y, dot);
                sum = fmaf(dot, ws, sum);
            }
        } else {
            const int steps = cols / 256;
            for (int s = 0; s < steps; ++s) {
                const int b32   = s * 8 + (lane >> 2);
                const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(x) + s * 32 + lane);
                const uint2 wv  = __ldcs(reinterpret_cast<const uint2*>(w) + s * 32 + lane);
                const float ws  = __half2float(__ushort_as_half(__ldcs(&sc[b32])));
                const signed char* bs = reinterpret_cast<const signed char*>(&wv);
                const float2 a = pair_of(xv.x), b = pair_of(xv.y), c = pair_of(xv.z), d = pair_of(xv.w);
                float dot = fmaf(float(bs[0]), a.x, 0.f);
                dot = fmaf(float(bs[1]), a.y, dot); dot = fmaf(float(bs[2]), b.x, dot); dot = fmaf(float(bs[3]), b.y, dot);
                dot = fmaf(float(bs[4]), c.x, dot); dot = fmaf(float(bs[5]), c.y, dot); dot = fmaf(float(bs[6]), d.x, dot);
                dot = fmaf(float(bs[7]), d.y, dot);
                sum = fmaf(dot, ws, sum);
            }
        }
    } else if (part.weights.bits == 6) {
        const int blocks32 = cols / 32;
        const unsigned* w  = reinterpret_cast<const unsigned*>(part.weights.data) +
                             std::int64_t(row) * blocks32 * 6;
        const auto* sc     = static_cast<const unsigned short*>(part.weights.scales) +
                             std::int64_t(row) * blocks32;
        const int full_steps = cols / 512;
        for (int s = 0; s < full_steps; ++s) {
            sum += q6_eval16(w, sc, x, blocks32, s, lane);
        }
        if ((cols & 511) && lane < 16) {
            sum += q6_eval16(w, sc, x, blocks32, full_steps, lane);
        }
    } else if (part.weights.coded) {
        const int chunks = cols / kChunk;
        const auto* w    = static_cast<const unsigned char*>(part.weights.data) +
                           std::int64_t(row) * chunks * ops::detail::kCodedBytes<kChunk>;
        const auto* v    = reinterpret_cast<const uint4*>(x) + lane;
        for (int c = 0; c < chunks; ++c) {
            const auto* p        = w + c * ops::detail::kCodedBytes<kChunk>;
            const uint2 low      = __ldcs(reinterpret_cast<const uint2*>(p + 8 * lane));
            const unsigned codes = __ldcs(reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane));
            const uint4 tail     = __ldcs(reinterpret_cast<const uint4*>(p + kChunk / 2 * 3));
            uint4 wd = ops::detail::coded_words(low.x, low.y, codes, ops::detail::coded_base4(tail));
            for (int k = 0; k < ops::detail::coded_exceptions(tail); ++k) {
                const unsigned record = ops::detail::coded_exception(tail, k);
                const int index       = int(record & 511u) - 8 * lane;
                if (index < 0 || index >= 8) { continue; }
                unsigned& word  = index < 4 ? (index < 2 ? wd.x : wd.y) : (index < 6 ? wd.z : wd.w);
                const int shift = index & 1 ? 24 : 8;
                word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
            }
            const uint4 xv = __ldg(&v[32 * c]);
            const float2 wa = pair_of(wd.x), wb = pair_of(wd.y), wc = pair_of(wd.z), we = pair_of(wd.w);
            const float2 xa = pair_of(xv.x), xb = pair_of(xv.y), xc = pair_of(xv.z), xe = pair_of(xv.w);
            sum = fmaf(wa.x, xa.x, sum); sum = fmaf(wa.y, xa.y, sum);
            sum = fmaf(wb.x, xb.x, sum); sum = fmaf(wb.y, xb.y, sum);
            sum = fmaf(wc.x, xc.x, sum); sum = fmaf(wc.y, xc.y, sum);
            sum = fmaf(we.x, xe.x, sum); sum = fmaf(we.y, xe.y, sum);
        }
    } else if (Mxfp8 && part.weights.scales) {
        const int chunks  = cols / kChunk;
        const auto* w     = static_cast<const unsigned char*>(part.weights.data) +
                            std::int64_t(row) * cols;
        const auto* sc    = static_cast<const unsigned char*>(part.weights.scales) +
                            std::int64_t(row) * (cols / 32);
        const auto* v     = reinterpret_cast<const uint4*>(x) + lane;
        for (int c = 0; c < chunks; ++c) {
            const uint2 codes = __ldcs(reinterpret_cast<const uint2*>(w + kChunk * c + 8 * lane));
            const unsigned e  = __ldcs(&sc[kChunk / 32 * c + lane / 4]);
            const float s     = __uint_as_float((e + 8u) << 23);
            const uint4 xv    = __ldg(&v[32 * c]);
            const float2 xa = pair_of(xv.x), xb = pair_of(xv.y), xc = pair_of(xv.z), xe = pair_of(xv.w);
            const float2 wa = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes.x));
            const float2 wb = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes.x >> 16));
            const float2 wc = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes.y));
            const float2 we = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes.y >> 16));
            sum = fmaf(wa.x * s, xa.x, sum); sum = fmaf(wa.y * s, xa.y, sum);
            sum = fmaf(wb.x * s, xb.x, sum); sum = fmaf(wb.y * s, xb.y, sum);
            sum = fmaf(wc.x * s, xc.x, sum); sum = fmaf(wc.y * s, xc.y, sum);
            sum = fmaf(we.x * s, xe.x, sum); sum = fmaf(we.y * s, xe.y, sum);
        }
    } else {
        const auto* w = reinterpret_cast<const uint4*>(
            static_cast<const unsigned char*>(part.weights.data) + std::int64_t(row) * cols * 2);
        const auto* v = reinterpret_cast<const uint4*>(x);
        const int steps = cols / 8;
        for (int i = lane; i < steps; i += 32) {
            const uint4 wd = __ldcs(&w[i]);
            const uint4 xv = __ldg(&v[i]);
            const float2 wa = pair_of(wd.x), wb = pair_of(wd.y), wc = pair_of(wd.z), we = pair_of(wd.w);
            const float2 xa = pair_of(xv.x), xb = pair_of(xv.y), xc = pair_of(xv.z), xe = pair_of(xv.w);
            sum = fmaf(wa.x, xa.x, sum); sum = fmaf(wa.y, xa.y, sum);
            sum = fmaf(wb.x, xb.x, sum); sum = fmaf(wb.y, xb.y, sum);
            sum = fmaf(wc.x, xc.x, sum); sum = fmaf(wc.y, xc.y, sum);
            sum = fmaf(we.x, xe.x, sum); sum = fmaf(we.y, xe.y, sum);
        }
    }
    const float z = warp_sum(sum);
    if (!lane) {
        if (part.fp32) {
            static_cast<float*>(part.out)[row] = z;
        } else {
            static_cast<B*>(part.out)[row] = stored(part, z);
        }
    }
}

// 16-lane half-warp Q6 kernel for cols == 768 (100% active lanes, 2 rows/warp = 8 rows/block).
__global__ void __launch_bounds__(kFastWarps * 32)
    project_1_q6_768_kernel(Projection part, const B* __restrict__ x) {
    constexpr int blocks32 = 24;
    const int tid = threadIdx.x, hlane = tid & 15, hrow = tid >> 4;
    const int row = blockIdx.x * (kFastWarps * 2) + hrow;
    if (row >= part.rows) { return; }
    const unsigned* w = reinterpret_cast<const unsigned*>(part.weights.data) +
                        std::int64_t(row) * blocks32 * 6;
    const auto* sc    = static_cast<const unsigned short*>(part.weights.scales) +
                        std::int64_t(row) * blocks32;
    float sum = q6_eval16(w, sc, x, blocks32, 0, hlane);
    sum      += q6_eval16(w, sc, x, blocks32, 0, hlane + 16);
    sum      += q6_eval16(w, sc, x, blocks32, 1, hlane);
    for (int d = 8; d; d >>= 1) { sum += __shfl_xor_sync(0xffffffff, sum, d); }
    if (!hlane) {
        if (part.fp32) {
            static_cast<float*>(part.out)[row] = sum;
        } else {
            static_cast<B*>(part.out)[row] = stored(part, sum);
        }
    }
}

// A row's storage, including the 3090 dense-bit forms.
enum class Form { Words, Coded, Dense8, Dense6, Mxfp8 };

template <Form F>
struct Columns;

template <>
struct Columns<Form::Words> {
    uint4 w[kWarpRows];
    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short*, int r,
                                         int cols, int c, int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c + 16 * lane);
    }
    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const float2 a = pair_of(w[r].x), b = pair_of(w[r].y), d = pair_of(w[r].z), e = pair_of(w[r].w);
        out[0] = a.x, out[1] = a.y, out[2] = b.x, out[3] = b.y;
        out[4] = d.x, out[5] = d.y, out[6] = e.x, out[7] = e.y;
    }
};

template <>
struct Columns<Form::Coded> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];
    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short*, int r,
                                         int cols, int c, int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }
    __device__ __forceinline__ void values(int r, int lane, float (&out)[8]) const {
        uint4 w = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                           ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? w.x : w.y) : (index < 6 ? w.z : w.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        const float2 a = pair_of(w.x), b = pair_of(w.y), d = pair_of(w.z), e = pair_of(w.w);
        out[0] = a.x, out[1] = a.y, out[2] = b.x, out[3] = b.y;
        out[4] = d.x, out[5] = d.y, out[6] = e.x, out[7] = e.y;
    }
};

template <int Bits>
struct RowColumns {
    float scale[kWarpRows] = {};
    __device__ __forceinline__ void load_scales(const unsigned short* scales, int r, int cols,
                                                int c, int lane) {
        scale[r] = __half2float(
            __ushort_as_half(scales[std::int64_t(r) * (cols / 32) + 8 * c + lane / 4]));
    }
};

template <>
struct Columns<Form::Dense8> : RowColumns<8> {
    uint2 code[kWarpRows];
    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        code[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + 256 * c + 8 * lane);
        load_scales(scales, r, cols, c, lane);
    }
    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const auto* bytes = reinterpret_cast<const signed char*>(&code[r]);
#pragma unroll
        for (int k = 0; k < 8; ++k) { out[k] = float(bytes[k]) * scale[r]; }
    }
};

template <>
struct Columns<Form::Dense6> : RowColumns<6> {
    uint2 word[kWarpRows];
    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        const auto* p = reinterpret_cast<const unsigned*>(at) +
                        std::int64_t(r) * (cols / 32) * 6 + 48 * c + (3 * lane) / 2;
        word[r] = make_uint2(p[0], p[1]);
        load_scales(scales, r, cols, c, lane);
    }
    __device__ __forceinline__ void values(int r, int lane, float (&out)[8]) const {
        const unsigned a = word[r].x, b = word[r].y;
        const unsigned lo = __funnelshift_r(a, b, (lane & 1) * 16);
        const unsigned hi = (lane & 1) ? b >> 8 : __funnelshift_r(a, b, 24);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = float(int((lo >> (6 * k)) & 63u) - 31) * scale[r];
            out[4 + k] = float(int((hi >> (6 * k)) & 63u) - 31) * scale[r];
        }
    }
};

template <>
struct Columns<Form::Mxfp8> {
    uint2 codes[kWarpRows];
    unsigned scale[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const void* scales, int r,
                                         int cols, int c, int lane) {
        codes[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + kChunk * c +
                                                   8 * lane);
        scale[r] = static_cast<const unsigned char*>(scales)[std::int64_t(r) * (cols / 32) +
                                                             kChunk / 32 * c + lane / 4];
    }

    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const float s = __uint_as_float((scale[r] + 8u) << 23);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? codes[r].x : codes[r].y;
            const float2 x =
                __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            out[2 * j]     = x.x * s;
            out[2 * j + 1] = x.y * s;
        }
    }
};

// Warp w of a block holds kWarpRows rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way. With S the block first copies the
// call's input rows to shared memory, where its warps read them: they no longer bring every token's
// columns of the next two chunks through L1 into registers, as many bytes as the weights they stream
// or more, and the registers this frees let more blocks share an SM (launch_projection).
template <int N, Form F, bool S>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded                ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Dense8 || F == Form::Mxfp8 ? std::int64_t(cols)
                                   : F == Form::Dense6              ? std::int64_t(cols / 32) * 24
                                                            : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* scales = [&] {
        if constexpr (F == Form::Mxfp8) {
            return part.weights.scales
                       ? static_cast<const void*>(
                             static_cast<const unsigned char*>(part.weights.scales) +
                             std::int64_t(first) * (cols / 32))
                       : nullptr;
        } else {
            return part.weights.scales
                       ? static_cast<const unsigned short*>(part.weights.scales) +
                             std::int64_t(first) * (cols / 32)
                       : nullptr;
        }
    }();
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    extern __shared__ uint4 staged[]; // S: the call's n input rows
    struct Chunk {
        Columns<F> w;
        uint4 x[S ? 1 : N]; // !S: each token's eight columns
    };
    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r < part.rows) { z.w.load(w, scales, r, cols, c, lane); }
        }
        if constexpr (!S) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
        if constexpr (S) { // the weights first, then each token's input read once from shared memory
            float wv[kWarpRows][8];
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) { z.w.values(r, lane, wv[r]); }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= n) { continue; }
                const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                             u = pair_of(in.w);
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) {
                    const float xv[8] = {p.x, p.y, q.x, q.y, s.x, s.y, u.x, u.y};
                    float f = sum[r][t];
#pragma unroll
                    for (int k = 0; k < 8; ++k) { f = fmaf(wv[r][k], xv[k], f); }
                    sum[r][t] = f;
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                float weight[8];
                z.w.values(r, lane, weight);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y),
                                 s = pair_of(z.x[t].z), u = pair_of(z.x[t].w);
                    const float xv[8] = {p.x, p.y, q.x, q.y, s.x, s.y, u.x, u.y};
                    float f = sum[r][t];
#pragma unroll
                    for (int k = 0; k < 8; ++k) { f = fmaf(weight[k], xv[k], f); }
                    sum[r][t] = f;
                }
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    if constexpr (S) {
        const auto* in = reinterpret_cast<const uint4*>(x);
        for (int i = int(threadIdx.x); i < n * cols / 8; i += int(blockDim.x)) { staged[i] = in[i]; }
        __syncthreads();
    }
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = stored(part, z);
            }
        }
    }
}

// A block's warps: four with the inputs staged, eight without.
template <bool S>
constexpr int kWarps = S ? 4 : 8;

int blocks_of(const Parts& parts, int rows) {
    int blocks = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + rows - 1) / rows; }
    return blocks;
}

// Block b: kWarpRows * kWarps<S> rows of one matrix. Only a call with an MXFP8 part takes the kernel
// with the MXFP8 reader, so that BF16 and 12-bit calls run the code they run without it. A block of
// rows of one part reads one form, so all its threads reach the staging's barrier (project_rows).
template <int N, bool Mxfp8, bool S>
__global__ void __launch_bounds__(32 * kWarps<S>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = kWarps<S> * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.bits == 8) {
        project_rows<N, Form::Dense8, S>(part, first, x, cols, n);
    } else if (part.weights.bits == 6) {
        project_rows<N, Form::Dense6, S>(part, first, x, cols, n);
    } else if (part.weights.coded) {
        project_rows<N, Form::Coded, S>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8, S>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words, S>(part, first, x, cols, n);
    }
}

// One row per warp, with the same eight-column lane assignment and FMA order as
// project_rows. Unpack once for all tokens, including the three chunks of Q6/768.
template <int N, Form F, int FixedCols = 0>
__device__ __forceinline__ void verify_row(const Projection& part, int row, int cols,
                                          const uint4* input) {
    if constexpr (FixedCols) { cols = FixedCols; }
    const int lane = threadIdx.x & 31;
    const auto* codes = static_cast<const unsigned char*>(part.weights.data) +
                        std::int64_t(row) * (F == Form::Dense6 ? cols / 4 * 3 : cols);
    using Scale = std::conditional_t<F == Form::Mxfp8, unsigned char, unsigned short>;
    const auto* scales = static_cast<const Scale*>(part.weights.scales) +
                         std::int64_t(row) * (cols / 32);
    float sum[N]{};
    for (int c = 0; c < cols / kChunk; ++c) {
        Columns<F> w;
        w.load(codes, scales, 0, cols, c, lane);
        float weights[8];
        w.values(0, lane, weights);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 v = input[t * (cols / 8) + 32 * c + lane];
            const float2 a = pair_of(v.x), b = pair_of(v.y), d = pair_of(v.z), e = pair_of(v.w);
            const float x[8] = {a.x, a.y, b.x, b.y, d.x, d.y, e.x, e.y};
#pragma unroll
            for (int k = 0; k < 8; ++k) { sum[t] = fmaf(weights[k], x[k], sum[t]); }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float y = warp_sum(sum[t]);
        if (lane == 0) {
            const auto at = std::int64_t(t) * part.rows + row;
            if (part.fp32) { static_cast<float*>(part.out)[at] = y; }
            else { static_cast<B*>(part.out)[at] = stored(part, y); }
        }
    }
}

template <int N>
__global__ void __launch_bounds__(kFastWarps * 32)
    verify_kernel(Projection part, const B* x, int cols) {
    extern __shared__ uint4 staged[];
    for (int i = threadIdx.x; i < N * cols / 8; i += blockDim.x) {
        staged[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();
    const int row = blockIdx.x * kFastWarps + (threadIdx.x >> 5);
    if (row >= part.rows) { return; }
    if (part.weights.bits == 6) {
        if (cols == 768) { verify_row<N, Form::Dense6, 768>(part, row, cols, staged); }
        else { verify_row<N, Form::Dense6>(part, row, cols, staged); }
    } else if (part.weights.bits == 8) {
        verify_row<N, Form::Dense8>(part, row, cols, staged);
    } else {
        verify_row<N, Form::Mxfp8>(part, row, cols, staged);
    }
}

// Two to four tokens' inputs that fit in 48 KiB wait in shared memory, read by blocks of four warps
// (S). One token stays on project_1_fast_kernel (1 row/warp, streaming loads).
template <bool Mxfp8, bool S>
void launch_projection_multi(const Parts& parts, bool coded, const B* x, int cols, int n,
                             std::size_t staged, cudaStream_t stream) {
    const int blocks = blocks_of(parts, kWarps<S> * kWarpRows), threads = 32 * kWarps<S>;
    if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if constexpr (!S) {
        project_kernel<8, Mxfp8, false><<<blocks, threads, 0, stream>>>(parts, x, cols, n);
    }
}

template <bool Mxfp8>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       cudaStream_t stream) {
    if (n == 1) {
        const int blocks = blocks_of(parts, kFastWarps);
        project_1_fast_kernel<Mxfp8><<<blocks, kFastWarps * 32, 0, stream>>>(parts, x, cols);
        return;
    }
    const std::size_t staged = std::size_t(n) * cols * sizeof(B);
    if (n <= 4 && staged <= kStagedBytes) {
        launch_projection_multi<Mxfp8, true>(parts, coded, x, cols, n, staged, stream);
    } else {
        launch_projection_multi<Mxfp8, false>(parts, coded, x, cols, n, 0, stream);
    }
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x = __half22float2(
            ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    // On sm_86 the smaller tile wins for latent projections at all three widths,
    // and for two Q6 rows of input. Larger input tiles amortize staging over 32 rows.
    const auto staged = std::size_t(n) * cols * sizeof(B);
    const bool latent_rows = cols == 768 && (list->weights.bits == 6 ||
                              list->weights.bits == 8 || list->weights.is_mxfp8());
    if (count == 1 && n >= 2 && n <= 4 && staged <= kStagedBytes &&
        (latent_rows || (n == 2 && list->weights.bits == 6 && cols <= 4096))) {
        const int blocks = (list->rows + kFastWarps - 1) / kFastWarps;
        const auto launch = [&](auto kernel) {
            kernel<<<blocks, kFastWarps * 32, staged, stream>>>(*list, x, cols);
        };
        if (n == 2) { launch(verify_kernel<2>); }
        else if (n == 3) { launch(verify_kernel<3>); }
        else { launch(verify_kernel<4>); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n == 1 && count == 1 && cols == 768 && list[0].weights.bits == 6) {
        const int blocks = (list[0].rows + kFastWarps * 2 - 1) / (kFastWarps * 2);
        project_1_q6_768_kernel<<<blocks, kFastWarps * 32, 0, stream>>>(list[0], x);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    Parts parts;
    parts.count = count;
    bool coded  = false, mxfp8 = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        coded |= list[i].weights.coded;
        mxfp8 |= list[i].weights.is_mxfp8();
    }
    if (mxfp8) {
        launch_projection<true>(parts, coded, x, cols, n, stream);
    } else {
        launch_projection<false>(parts, coded, x, cols, n, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int Bits>
__global__ void __launch_bounds__(256)
    rows_decode_kernel(const unsigned char* __restrict__ codes,
                       const unsigned short* __restrict__ scales, int cols,
                       B* __restrict__ out, std::int64_t count) {
    // Eight adjacent codes share one scale; each output vector is naturally aligned.
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i * 8 >= count) { return; }
    const int lane = int(i & 31);
    Columns<Bits == 8 ? Form::Dense8 : Form::Dense6> w;
    w.load(codes, scales, 0, cols, int(i / 32), lane);
    float v[8];
    w.values(0, lane, v);
    reinterpret_cast<uint4*>(out)[i] = {pack(v[0], v[1]), pack(v[2], v[3]),
                                         pack(v[4], v[5]), pack(v[6], v[7])};
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    if (matrix.bits == 8 || matrix.bits == 6) {
        const auto* codes = static_cast<const unsigned char*>(matrix.data) +
                            rows_code_bytes(matrix.bits, first, cols);
        const auto* scales = static_cast<const unsigned short*>(matrix.scales) +
                             std::int64_t(first) * (cols / 32);
        const std::int64_t count = std::int64_t(rows) * cols;
        const auto grid          = static_cast<unsigned>((count / 8 + 255) / 256);
        if (matrix.bits == 8) {
            rows_decode_kernel<8><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        } else {
            rows_decode_kernel<6><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.is_mxfp8() || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
    quantize_rows_kernel(const B* __restrict__ in, int bits, unsigned char* __restrict__ codes,
                         unsigned short* __restrict__ scales, std::int64_t blocks) {
    const std::int64_t block = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= blocks) { return; }
    const B* source   = in + block * 32;
    const float level = bits == 6 ? 31.0F : 127.0F;
    float amax        = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(__bfloat162float(source[j]))); }
    const float scale = amax / level;
    scales[block]     = __half_as_ushort(__float2half(scale));
    int q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = scale > 0.0F ? __bfloat162float(source[j]) / scale : 0.0F;
        q[j]          = min(max(int(lroundf(v)), -int(level)), int(level));
    }
    if (bits == 8) {
        auto* out = reinterpret_cast<signed char*>(codes + block * 32);
#pragma unroll
        for (int j = 0; j < 32; ++j) { out[j] = static_cast<signed char>(q[j]); }
    } else {
        unsigned long long word[3] = {0, 0, 0};
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const auto code = static_cast<unsigned long long>(q[j] + 31);
            const int bit = 6 * j, at = bit >> 6, shift = bit & 63;
            word[at] |= code << shift;
            if (shift > 58) { word[at + 1] |= code >> (64 - shift); }
        }
        auto* out = reinterpret_cast<unsigned long long*>(codes + block * 24);
#pragma unroll
        for (int k = 0; k < 3; ++k) { out[k] = word[k]; }
    }
}

void quantize_rows(const B* in, int rows, int cols, int bits, void* packed,
                   cudaStream_t stream) {
    if (cols % 32 || (bits != 6 && bits != 8)) {
        throw std::invalid_argument("Mistral 5 row quantization: bad shape or width");
    }
    auto* codes  = static_cast<unsigned char*>(packed);
    auto* scales = reinterpret_cast<unsigned short*>(codes + rows_scale_offset(bits, rows, cols));
    const std::int64_t blocks = std::int64_t(rows) * (cols / 32);
    quantize_rows_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, stream>>>(
        in, bits, codes, scales, blocks);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d   = most / 127.F;
    const float inv = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels

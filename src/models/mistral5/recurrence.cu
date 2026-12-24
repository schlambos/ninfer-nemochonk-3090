// The recurrent mixer over a prompt chunk: its causal convolutions in time segments, then its
// three Householder updates a token as one scan through the tokens.
//
// A token turns a head's state S [value][key] into S <- g S, then three times
// S <- S + b (v - S k') k'^T with k' = k / |k|. Keep decode's FP32 reduction tree
// and apply each correction before taking the next dot product. Expanding the dots using
// precomputed key inner products changes rounding, including which BF16 output is stored.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/memory.cuh"
#include "ops/common/device_tier.h"
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ninfer::models::mistral5::kernels {
namespace nano_detail {
namespace {

constexpr int heads = Nano::heads;
constexpr int kSegment = 64;

// The raw rows before each segment of [history | x], and the last three of it, for q, k and v in
// one launch (64-token tiles, <= 3.2 MiB scratch at n=2048).
constexpr int kQDim = 3072, kKDim = 9216, kVDim = 4608;
constexpr int kQBlocks = kQDim / 512, kKBlocks = kKDim / 512, kVBlocks = kVDim / 512;

__global__ void gdp_prep_save_kernel(Delta d, const B* past, B* edges, int n) {
    const int bx = int(blockIdx.x), seg = int(blockIdx.y);
    const int segments = (n + kSegment - 1) / kSegment;
    int dim, ch0;
    const B* x;
    const B* p;
    B* ebase;
    if (bx < kQBlocks) {
        dim = kQDim; ch0 = bx * 512; x = d.q; p = past; ebase = edges;
    } else if (bx < kQBlocks + kKBlocks) {
        dim = kKDim; ch0 = (bx - kQBlocks) * 512; x = d.k; p = past + 3 * kQDim;
        ebase = edges + std::int64_t(3 * (segments + 1)) * kQDim;
    } else {
        dim = kVDim; ch0 = (bx - kQBlocks - kKBlocks) * 512; x = d.v;
        p = past + 3 * (kQDim + kKDim);
        ebase = edges + std::int64_t(3 * (segments + 1)) * (kQDim + kKDim);
    }
    const int begin = min(seg * kSegment, n);
    const int pair  = (ch0 >> 1) + int(threadIdx.x);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int row = begin - 3 + j;
        const auto* from =
            reinterpret_cast<const unsigned*>(row < 0 ? p + (row + 3) * dim : x + std::int64_t(row) * dim);
        reinterpret_cast<unsigned*>(ebase + std::int64_t(3 * seg + j) * dim)[pair] = from[pair];
    }
}

// Block (c, s): 512 channels of q, k or v in segment s, eight tokens read ahead of their outputs.
__global__ void gdp_prep_tile_kernel(Delta d, Weight q_conv, Weight k_conv, Weight v_conv,
                                     const B* edges, B* past, int n) {
    const int bx = int(blockIdx.x), segment = int(blockIdx.y);
    const int segments = (n + kSegment - 1) / kSegment;
    int dim, ch0;
    B* x;
    Weight weights;
    const B* ebase;
    B* p;
    if (bx < kQBlocks) {
        dim = kQDim; ch0 = bx * 512; x = d.q; weights = q_conv; ebase = edges; p = past;
    } else if (bx < kQBlocks + kKBlocks) {
        dim = kKDim; ch0 = (bx - kQBlocks) * 512; x = d.k; weights = k_conv;
        ebase = edges + std::int64_t(3 * (segments + 1)) * kQDim; p = past + 3 * kQDim;
    } else {
        dim = kVDim; ch0 = (bx - kQBlocks - kKBlocks) * 512; x = d.v; weights = v_conv;
        ebase = edges + std::int64_t(3 * (segments + 1)) * (kQDim + kKDim);
        p = past + 3 * (kQDim + kKDim);
    }
    constexpr int kAhead = 8;
    const int pair  = (ch0 >> 1) + int(threadIdx.x);
    const int first = segment * kSegment, last = min(n, first + kSegment);
    const auto* edge = reinterpret_cast<const unsigned*>(ebase) + pair;
    float2 w[4], u[3];
    const uint4 bits = static_cast<const uint4*>(weights)[pair]; // channel 2 pair, then 2 pair + 1
    const float2 a = pair_of(bits.x), b = pair_of(bits.y), c = pair_of(bits.z), e = pair_of(bits.w);
    w[0] = {a.x, c.x}, w[1] = {a.y, c.y}, w[2] = {b.x, e.x}, w[3] = {b.y, e.y};
#pragma unroll
    for (int i = 0; i < 3; ++i) { u[i] = pair_of(edge[(3 * segment + i) * (dim / 2)]); }
    auto* rows = reinterpret_cast<unsigned*>(x) + pair;
    for (int t = first; t < last; t += kAhead) {
        unsigned raw[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            raw[i] = t + i < last ? rows[std::int64_t(t + i) * (dim / 2)] : 0;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float2 z = pair_of(raw[i]);
            const float rv = w[0].x * u[0].x + w[1].x * u[1].x + w[2].x * u[2].x + w[3].x * z.x;
            const float qv = w[0].y * u[0].y + w[1].y * u[1].y + w[2].y * u[2].y + w[3].y * z.y;
            if (t + i < last) {
                rows[std::int64_t(t + i) * (dim / 2)] = pack(rv * sigmoid(rv), qv * sigmoid(qv));
            }
            u[0] = u[1], u[1] = u[2], u[2] = z;
        }
    }
    if (last == n) {
        auto* out = reinterpret_cast<unsigned*>(p) + pair;
#pragma unroll
        for (int i = 0; i < 3; ++i) { out[i * (dim / 2)] = edge[(3 * segments + i) * (dim / 2)]; }
    }
}

// Decay, gates, inverse key norms and query factor: one warp per (token, head).
struct Record {
    float decay, b0, b1, b2, i0, i1, i2, qn;
};
static_assert(sizeof(Record) == 32);

__global__ void record_kernel(Delta d, Weight a_log, Weight dt, Record* records, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= n * heads) { return; }
    const int h = w % heads;
    float sums[4] = {};
#pragma unroll
    for (int i = 0; i < key / 32; ++i) {
        const int c = 32 * i + lane;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float k = get(d.k, (3 * w + r) * key + c);
            sums[r] += k * k;
        }
        const float q = get(d.q, w * key + c);
        sums[3] += q * q;
    }
#pragma unroll
    for (float& s : sums) { s = warp_sum(s); }
    if (lane) { return; }
    Record r;
    r.decay = decay_of<Nano>(get(d.decay, w), get(a_log, h), get(dt, h));
    r.b0 = sigmoid(get(d.beta, 3 * w)), r.b1 = sigmoid(get(d.beta, 3 * w + 1));
    r.b2 = sigmoid(get(d.beta, 3 * w + 2));
    r.i0 = rsqrtf(sums[0] + 1e-6f), r.i1 = rsqrtf(sums[1] + 1e-6f), r.i2 = rsqrtf(sums[2] + 1e-6f);
    r.qn = rsqrtf(key * (sums[3] + 1e-6f));
    records[w] = r;
}

// Block (head, Rows rows of its state): kLanes lanes a row, lane l keeping keys l + kLanes j.
// kStage tokens at a time wait in shared memory as FP32 (their keys, query, the block's
// targets and their record) while the next kStage arrive in registers.
constexpr int kLanes = 8, kStage = 8, kKeys = key / kLanes;

template <int Rows>
struct Stage {
    float k[kStage][3][key], q[kStage][key], v[kStage][3][Rows];
    Record record[kStage];
};

template <int Rows>
__global__ void __launch_bounds__(Rows* kLanes)
    scan_kernel(Delta d, const Record* records, float* state, int n) {
    constexpr int kThreads = Rows * kLanes, kTargets = Rows / 8;
    constexpr int kUnits = 3 * key / 8 + key / 8 + 3 * kTargets + sizeof(Record) / 16; // 16 bytes
    constexpr int kLoads = (kStage * kUnits + kThreads - 1) / kThreads;
    static_assert(Rows % 8 == 0 && sizeof(Stage<Rows>) * 2 <= 48 * 1024);
    __shared__ __align__(16) Stage<Rows> stages[2];
    const int h = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x;
    const int l = tid % kLanes, at = tid / kLanes, row = first + at;
    float s[kKeys];
    float* own = state + (std::int64_t(h) * value + row) * key + l;
#pragma unroll
    for (int i = 0; i < kKeys; ++i) { s[i] = own[i * kLanes]; }
    uint4 loads[kLoads];
    const auto fetch = [&](int stage) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            const int t    = stage * kStage + j;
            loads[i]       = make_uint4(0, 0, 0, 0);
            if (unit >= kStage * kUnits || t >= n) { continue; }
            const std::int64_t th = std::int64_t(t) * heads + h;
            const uint4* from;
            if (u < 3 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.k + th * 3 * key) + u;
            } else if (u < 4 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.q + th * key) + (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                const B* targets = d.v + (3 * th + x / kTargets) * value + first;
                from = reinterpret_cast<const uint4*>(targets) + x % kTargets;
            } else {
                from = reinterpret_cast<const uint4*>(records + th) + (x - 3 * kTargets);
            }
            loads[i] = *from;
        }
    };
    const auto put = [&](Stage<Rows>& z) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            if (unit >= kStage * kUnits) { continue; }
            const uint4 w = loads[i];
            float* to;
            if (u < 3 * key / 8) {
                to = &z.k[j][0][0] + 8 * u;
            } else if (u < 4 * key / 8) {
                to = &z.q[j][0] + 8 * (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                to = &z.v[j][x / kTargets][0] + 8 * (x % kTargets);
            } else {
                reinterpret_cast<uint4*>(&z.record[j])[x - 3 * kTargets] = w;
                continue;
            }
            const float2 a = pair_of(w.x), b = pair_of(w.y), c = pair_of(w.z), e = pair_of(w.w);
            reinterpret_cast<float4*>(to)[0] = make_float4(a.x, a.y, b.x, b.y);
            reinterpret_cast<float4*>(to)[1] = make_float4(c.x, c.y, e.x, e.y);
        }
    };
    // Each lane owns four of delta_kernel's 32 partial sums. The first two
    // butterfly steps are local, the other three stay within the eight-lane row.
    const auto dot = [&](const float* x) {
        float a[4] = {};
#pragma unroll
        for (int i = 0; i < kKeys; ++i) { a[i % 4] = fmaf(x[l + kLanes * i], s[i], a[i % 4]); }
        float sum = (a[0] + a[2]) + (a[1] + a[3]);
#pragma unroll
        for (int m = kLanes / 2; m; m >>= 1) { sum += __shfl_xor_sync(0xffffffff, sum, m); }
        return sum;
    };
    const auto step = [&](const Stage<Rows>& z, int j, int t) {
        const Record& r = z.record[j];
#pragma unroll
        for (float& x : s) { x *= r.decay; }
        const auto& k = z.k[j];
        const float inv[3] = {r.i0, r.i1, r.i2}, beta[3] = {r.b0, r.b1, r.b2};
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float err = z.v[j][u][at] - dot(k[u]) * inv[u];
            const float scale = beta[u] * err * inv[u];
#pragma unroll
            for (int i = 0; i < kKeys; ++i) { s[i] = fmaf(scale, k[u][l + kLanes * i], s[i]); }
        }
        const float out = dot(z.q[j]) * r.qn;
        if (l == 0) {
            d.out[(std::int64_t(t) * heads + h) * value + row] = __float2bfloat16_rn(out);
        }
    };
    fetch(0);
    put(stages[0]);
    __syncthreads();
    for (int stage = 0; stage * kStage < n; ++stage) {
        fetch(stage + 1);
        const auto& z = stages[stage & 1];
#pragma unroll 1
        for (int j = 0, t = stage * kStage; j < kStage && t < n; ++j, ++t) { step(z, j, t); }
        put(stages[(stage + 1) & 1]); // read by the stage before, which every warp has left
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kKeys; ++i) { own[i * kLanes] = s[i]; }
}

// Chunkwise Tensor-Core WY-representation GDP for single-segment prefills on sm_80+:
// chunk C=16 tokens -> M=48 micro-steps; FP16 mma.sync.m16n8k16 with FP32 accumulators,
// FP32 (I+L)^-1 inversion, FP32 recurrent state S and FP32 inter-chunk output O_buf.
// Up to WY_PMAX=512 tokens (32 chunks) per pass: 18.14 MiB (W,U,G) + 3.00 MiB (O_buf) aliased
// inside idle workspace scratch.
constexpr int kWyC = 16, kWyM = kWyC * 3, kWyPmax = 512;
constexpr float kSqrtKey    = 11.3137084989847604f;
constexpr float kInvSqrtKey = 0.08838834764831845f;

inline std::size_t align256_bytes(std::size_t n) { return (n + 255) & ~std::size_t(255); }

std::size_t wy_workspace_bytes(int n) {
    if (n < span_tokens) { return 0; }
    const int plen            = std::min(n, kWyPmax);
    const std::size_t ncp     = std::size_t((plen + kWyC - 1) / kWyC);
    const std::size_t w_bytes = align256_bytes(ncp * heads * kWyM * key * sizeof(__half));
    const std::size_t u_bytes = align256_bytes(ncp * heads * kWyM * value * sizeof(float));
    const std::size_t g_bytes = align256_bytes(ncp * heads * kWyM * sizeof(float));
    const std::size_t o_bytes = align256_bytes(std::size_t(plen) * heads * value * sizeof(float));
    return w_bytes + u_bytes + g_bytes + o_bytes;
}

#if !defined(NINFER_PRE_SM80_DEVICE)
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float4 load_bf16x4(const B* p) {
    const uint2 bits = *reinterpret_cast<const uint2*>(p);
    const float2 a = pair_of(bits.x), b = pair_of(bits.y);
    return {a.x, a.y, b.x, b.y};
}

__device__ __forceinline__ float rec_inv(const Record& rec, int x) {
    return x == 0 ? rec.i0 : (x == 1 ? rec.i1 : rec.i2);
}

__device__ __forceinline__ float rec_beta(const Record& rec, int x) {
    return x == 0 ? rec.b0 : (x == 1 ? rec.b1 : rec.b2);
}

__global__ void __launch_bounds__(128)
    wy1_tc_kernel(Delta d, const Record* __restrict__ records, Weight a_log, Weight dt,
                  __half* __restrict__ W_buf, float* __restrict__ U_buf, float* __restrict__ G_buf,
                  int pass_off, int pass_len) {
    const int ci = int(blockIdx.x), h = int(blockIdx.y);
    const int tid = int(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int ts   = pass_off + ci * kWyC;
    const int clen = min(kWyC, pass_len - ci * kWyC);
    if (clen <= 0) { return; }
    const int mlen = clen * 3;

    __shared__ __half sk[kWyM][key + 8];
    __shared__ float sT[kWyM][kWyM];
    __shared__ __half sTh[kWyM][kWyM + 8];
    __shared__ float sG[kWyM], sB[kWyM], sSc[kWyM];

    // 1. Load normalized K -> FP16 sk[kWyM][key], compute FP32 sG and sB
    const int krow_t = tid >> 5, kcol4 = (tid & 31) * 4;
    for (int i0 = 0; i0 < kWyM; i0 += 4) {
        const int i = i0 + krow_t;
        if (i < mlen) {
            const int t = ts + i / 3, x = i % 3;
            const std::int64_t th = std::int64_t(t) * heads + h;
            const float inv       = rec_inv(records[th], x);
            const float4 kv       = load_bf16x4(d.k + (th * 3 + x) * key + kcol4);
            *reinterpret_cast<uint32_t*>(&sk[i][kcol4]) =
                pack_h2(__float2half(kv.x * inv), __float2half(kv.y * inv));
            *reinterpret_cast<uint32_t*>(&sk[i][kcol4 + 2]) =
                pack_h2(__float2half(kv.z * inv), __float2half(kv.w * inv));
        } else {
            *reinterpret_cast<uint2*>(&sk[i][kcol4]) = make_uint2(0, 0);
        }
    }
    if (tid < kWyM) {
        if (tid < mlen) {
            const int t = ts + tid / 3, x = tid % 3;
            sB[tid] = rec_beta(records[std::int64_t(t) * heads + h], x);
        } else {
            sB[tid] = 0.f;
        }
    }
    if (tid == 0) {
        const float ea = expf(get(a_log, h)), db = get(dt, h);
        float acc = 0.f;
        for (int t = 0; t < clen; ++t) {
            const float xa = get(d.decay, std::int64_t(ts + t) * heads + h) + db;
            acc += -ea * (xa > 20.f ? xa : log1pf(expf(xa)));
            sG[t * 3] = sG[t * 3 + 1] = sG[t * 3 + 2] = acc;
        }
        for (int i = mlen; i < kWyM; ++i) { sG[i] = acc; }
    }
    __syncthreads();
    if (tid < kWyM) { G_buf[(std::int64_t(ci) * heads + h) * kWyM + tid] = sG[tid]; }

    // 2. Strictly lower-triangular L[i][j] = beta[i] * exp(G[i] - G[j]) * dot(k[i], k[j])
    for (int tile = wid; tile < (kWyM / 16) * (kWyM / 8); tile += 4) {
        const int m0 = (tile / (kWyM / 8)) * 16, n0 = (tile % (kWyM / 8)) * 8;
        if (m0 + 15 <= n0) {
            sT[m0 + r][n0 + c] = 0.f;
            sT[m0 + r][n0 + c + 1] = 0.f;
            sT[m0 + r + 8][n0 + c] = 0.f;
            sT[m0 + r + 8][n0 + c + 1] = 0.f;
            continue;
        }
        float v0[4] = {};
#    pragma unroll
        for (int k0 = 0; k0 < key; k0 += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sk[m0 + r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sk[m0 + r + 8][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sk[m0 + r][k0 + c + 8]),
                *reinterpret_cast<const uint32_t*>(&sk[m0 + r + 8][k0 + c + 8])};
            const uint32_t bv[2] = {
                *reinterpret_cast<const uint32_t*>(&sk[n0 + r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sk[n0 + r][k0 + c + 8])};
            mma_f16(v0, av, bv);
        }
        auto put = [&](int i, int j, float dot) {
            sT[i][j] = (i > j && i < mlen) ? sB[i] * expf(sG[i] - sG[j]) * dot
                                           : (i == j ? 1.f : 0.f);
        };
        put(m0 + r, n0 + c, v0[0]);
        put(m0 + r, n0 + c + 1, v0[1]);
        put(m0 + r + 8, n0 + c, v0[2]);
        put(m0 + r + 8, n0 + c + 1, v0[3]);
    }
    __syncthreads();

    // 3. Invert (I + L) -> T in place in FP32 sT[kWyM][kWyM]
    for (int i = 1; i < mlen; ++i) {
        float val = 0.f;
        if (tid < i) {
            val = -sT[i][tid];
            for (int kk = tid + 1; kk < i; ++kk) { val = fmaf(-sT[i][kk], sT[kk][tid], val); }
        }
        __syncthreads();
        if (tid < i) { sT[i][tid] = val; }
        __syncthreads();
    }
    if (tid < kWyM) { sSc[tid] = tid < mlen ? sB[tid] * expf(sG[tid]) : 0.f; }
    for (int i = 0; i < kWyM; ++i) {
        if (tid < kWyM) { sTh[i][tid] = __float2half(i < mlen && tid <= i ? sT[i][tid] : 0.f); }
    }
    __syncthreads();

    // 4. Scale sk <- beta * exp(G) * K, then W = T @ sk -> FP16 W_buf
    for (int i = 0; i < mlen; ++i) {
        sk[i][tid] = __float2half(__half2float(sk[i][tid]) * sSc[i]);
    }
    __syncthreads();
    __half* Wout = W_buf + (std::int64_t(ci) * heads + h) * kWyM * key;
    for (int tile = wid; tile < (kWyM / 16) * (key / 8); tile += 4) {
        const int m0 = (tile / (key / 8)) * 16, n0 = (tile % (key / 8)) * 8;
        float v0[4] = {};
#    pragma unroll
        for (int k0 = 0; k0 < kWyM; k0 += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r + 8][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r][k0 + c + 8]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r + 8][k0 + c + 8])};
            const uint32_t bv[2] = {pack_h2(sk[k0 + c][n0 + r], sk[k0 + c + 1][n0 + r]),
                                    pack_h2(sk[k0 + c + 8][n0 + r], sk[k0 + c + 9][n0 + r])};
            mma_f16(v0, av, bv);
        }
        *reinterpret_cast<uint32_t*>(&Wout[std::int64_t(m0 + r) * key + n0 + c]) =
            pack_h2(__float2half(v0[0]), __float2half(v0[1]));
        *reinterpret_cast<uint32_t*>(&Wout[std::int64_t(m0 + r + 8) * key + n0 + c]) =
            pack_h2(__float2half(v0[2]), __float2half(v0[3]));
    }
    __syncthreads();

    // 5. Load beta * V -> FP16 sk[kWyM][value], then U = T @ sk -> FP32 U_buf
    if (tid < value) {
        for (int i = 0; i < kWyM; ++i) {
            if (i < mlen) {
                const int t = ts + i / 3, x = i % 3;
                const std::int64_t th = std::int64_t(t) * heads + h;
                sk[i][tid]            = __float2half(get(d.v, (th * 3 + x) * value + tid) * sB[i]);
            } else {
                sk[i][tid] = __float2half(0.f);
            }
        }
    }
    __syncthreads();
    float* Uout = U_buf + (std::int64_t(ci) * heads + h) * kWyM * value;
    for (int tile = wid; tile < (kWyM / 16) * (value / 8); tile += 4) {
        const int m0 = (tile / (value / 8)) * 16, n0 = (tile % (value / 8)) * 8;
        float v0[4] = {};
#    pragma unroll
        for (int k0 = 0; k0 < kWyM; k0 += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r + 8][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r][k0 + c + 8]),
                *reinterpret_cast<const uint32_t*>(&sTh[m0 + r + 8][k0 + c + 8])};
            const uint32_t bv[2] = {pack_h2(sk[k0 + c][n0 + r], sk[k0 + c + 1][n0 + r]),
                                    pack_h2(sk[k0 + c + 8][n0 + r], sk[k0 + c + 9][n0 + r])};
            mma_f16(v0, av, bv);
        }
        Uout[std::int64_t(m0 + r) * value + n0 + c]         = v0[0];
        Uout[std::int64_t(m0 + r) * value + n0 + c + 1]     = v0[1];
        Uout[std::int64_t(m0 + r + 8) * value + n0 + c]     = v0[2];
        Uout[std::int64_t(m0 + r + 8) * value + n0 + c + 1] = v0[3];
    }
}

__global__ void __launch_bounds__(128)
    wy2_tc_kernel(Delta d, const Record* __restrict__ records, const __half* __restrict__ W_buf,
                  float* __restrict__ U_buf, const float* __restrict__ G_buf,
                  float* __restrict__ state, float* __restrict__ O_buf, int pass_off,
                  int pass_len) {
    // 4 blocks per head (16 V-columns each -> 96 blocks). State in ninfer is [head][value][key],
    // transposed on load/store relative to S_reg[key][value].
    const int h = int(blockIdx.x) >> 2, j0 = (int(blockIdx.x) & 3) * 16;
    const int tid = int(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int kw0 = wid * 32;
    const int nc  = (pass_len + kWyC - 1) / kWyC;
    const int krow4 = tid >> 5, kcol4 = (tid & 31) * 4;
    const int wrow8 = tid >> 4, wcol8 = (tid & 15) * 8;
    float* s_ptr = state + (std::int64_t(h) * value + j0) * key;

    float S_reg[2][2][4];
#    pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int k0 = kw0 + mt * 16;
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int jc    = nt * 8 + c;
            S_reg[mt][nt][0] = s_ptr[std::int64_t(jc) * key + k0 + r];
            S_reg[mt][nt][1] = s_ptr[std::int64_t(jc + 1) * key + k0 + r];
            S_reg[mt][nt][2] = s_ptr[std::int64_t(jc) * key + k0 + r + 8];
            S_reg[mt][nt][3] = s_ptr[std::int64_t(jc + 1) * key + k0 + r + 8];
        }
    }

    __shared__ __half sW[kWyM][key + 8];
    __shared__ __half sS[key][24];
    __shared__ float sred[4][kWyM][16];
    __shared__ __half sU[kWyM][24];
    __shared__ float sG[kWyM], sExp[kWyM];

    for (int ci = 0; ci < nc; ++ci) {
        const int clen = min(kWyC, pass_len - ci * kWyC);
        const int mlen = clen * 3;
        const int ts   = pass_off + ci * kWyC;
        const __half* Win = W_buf + (std::int64_t(ci) * heads + h) * kWyM * key;
        float* Uio        = U_buf + (std::int64_t(ci) * heads + h) * kWyM * value;
        const float* Gin  = G_buf + (std::int64_t(ci) * heads + h) * kWyM;

        if (tid < kWyM) { sG[tid] = Gin[tid]; }
#    pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int k0 = kw0 + mt * 16;
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<uint32_t*>(&sS[k0 + r][nt * 8 + c]) =
                    pack_h2(__float2half(S_reg[mt][nt][0]), __float2half(S_reg[mt][nt][1]));
                *reinterpret_cast<uint32_t*>(&sS[k0 + r + 8][nt * 8 + c]) =
                    pack_h2(__float2half(S_reg[mt][nt][2]), __float2half(S_reg[mt][nt][3]));
            }
        }
#    pragma unroll
        for (int i0 = 0; i0 < kWyM; i0 += 8) {
            *reinterpret_cast<uint4*>(&sW[i0 + wrow8][wcol8]) =
                *reinterpret_cast<const uint4*>(&Win[std::int64_t(i0 + wrow8) * key + wcol8]);
        }
        __syncthreads();

        // 1. U_new = U - W @ S
#    pragma unroll
        for (int m0 = 0; m0 < kWyM; m0 += 16) {
            float acc[2][4] = {};
#    pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kw0 + kt * 16;
                const uint32_t av[4] = {
                    *reinterpret_cast<const uint32_t*>(&sW[m0 + r][k0 + c]),
                    *reinterpret_cast<const uint32_t*>(&sW[m0 + r + 8][k0 + c]),
                    *reinterpret_cast<const uint32_t*>(&sW[m0 + r][k0 + c + 8]),
                    *reinterpret_cast<const uint32_t*>(&sW[m0 + r + 8][k0 + c + 8])};
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t bv[2] = {
                        pack_h2(sS[k0 + c][nt * 8 + r], sS[k0 + c + 1][nt * 8 + r]),
                        pack_h2(sS[k0 + c + 8][nt * 8 + r], sS[k0 + c + 9][nt * 8 + r])};
                    mma_f16(acc[nt], av, bv);
                }
            }
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sred[wid][m0 + r][nt * 8 + c]         = acc[nt][0];
                sred[wid][m0 + r][nt * 8 + c + 1]     = acc[nt][1];
                sred[wid][m0 + r + 8][nt * 8 + c]     = acc[nt][2];
                sred[wid][m0 + r + 8][nt * 8 + c + 1] = acc[nt][3];
            }
        }
        if (tid < kWyC) { sExp[tid] = tid < clen ? expf(sG[tid * 3 + 2]) : 0.f; }
        __syncthreads();
        for (int idx = tid; idx < kWyM * 16; idx += 128) {
            const int i = idx >> 4, jj = idx & 15;
            if (i < mlen) {
                const float sum = sred[0][i][jj] + sred[1][i][jj] + sred[2][i][jj] + sred[3][i][jj];
                const float un  = Uio[std::int64_t(i) * value + j0 + jj] - sum;
                Uio[std::int64_t(i) * value + j0 + jj] = un;
                sU[i][jj]                              = __float2half(un);
            } else {
                sU[i][jj] = __float2half(0.f);
            }
        }
        // Unit-norm Q * exp(G_q) -> sW[0..15][0..127] (scale 1/sqrt(key) applied in FP32 after MMA)
#    pragma unroll
        for (int t0 = 0; t0 < kWyC; t0 += 4) {
            const int t = t0 + krow4;
            if (t < clen) {
                const std::int64_t th = std::int64_t(ts + t) * heads + h;
                const float sc        = records[th].qn * kSqrtKey * sExp[t];
                const float4 qv       = load_bf16x4(d.q + th * key + kcol4);
                *reinterpret_cast<uint32_t*>(&sW[t][kcol4]) =
                    pack_h2(__float2half(qv.x * sc), __float2half(qv.y * sc));
                *reinterpret_cast<uint32_t*>(&sW[t][kcol4 + 2]) =
                    pack_h2(__float2half(qv.z * sc), __float2half(qv.w * sc));
            } else {
                *reinterpret_cast<uint2*>(&sW[t][kcol4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // 2. O_inter = inv_sqrt(key) * (Q_unit * exp(G_q)) @ S -> FP32 O_buf
        {
            float acc[2][4] = {};
#    pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kw0 + kt * 16;
                const uint32_t av[4] = {
                    *reinterpret_cast<const uint32_t*>(&sW[r][k0 + c]),
                    *reinterpret_cast<const uint32_t*>(&sW[r + 8][k0 + c]),
                    *reinterpret_cast<const uint32_t*>(&sW[r][k0 + c + 8]),
                    *reinterpret_cast<const uint32_t*>(&sW[r + 8][k0 + c + 8])};
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t bv[2] = {
                        pack_h2(sS[k0 + c][nt * 8 + r], sS[k0 + c + 1][nt * 8 + r]),
                        pack_h2(sS[k0 + c + 8][nt * 8 + r], sS[k0 + c + 9][nt * 8 + r])};
                    mma_f16(acc[nt], av, bv);
                }
            }
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sred[wid][r][nt * 8 + c]         = acc[nt][0];
                sred[wid][r][nt * 8 + c + 1]     = acc[nt][1];
                sred[wid][r + 8][nt * 8 + c]     = acc[nt][2];
                sred[wid][r + 8][nt * 8 + c + 1] = acc[nt][3];
            }
        }
        const float gend = sG[mlen - 1];
        if (tid < kWyM) { sExp[tid] = tid < mlen ? expf(gend - sG[tid]) : 0.f; }
        __syncthreads();
        for (int idx = tid; idx < kWyC * 16; idx += 128) {
            const int t = idx >> 4, jj = idx & 15;
            if (t < clen) {
                const float sum = sred[0][t][jj] + sred[1][t][jj] + sred[2][t][jj] + sred[3][t][jj];
                O_buf[(std::int64_t(ci * kWyC + t) * heads + h) * value + j0 + jj] =
                    sum * kInvSqrtKey;
            }
        }

        // 3. S_reg = exp(G_end) * S_reg + (K_unit * exp(G_end - G))^T @ U_new
        const float dend = expf(gend);
#    pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#    pragma unroll
                for (int x = 0; x < 4; ++x) { S_reg[mt][nt][x] *= dend; }
#    pragma unroll
        for (int i0 = 0; i0 < kWyM; i0 += 4) {
            const int i = i0 + krow4;
            if (i < mlen) {
                const int t = ts + i / 3, x = i % 3;
                const std::int64_t th = std::int64_t(t) * heads + h;
                const float sc        = rec_inv(records[th], x) * sExp[i];
                const float4 kv       = load_bf16x4(d.k + (th * 3 + x) * key + kcol4);
                *reinterpret_cast<uint32_t*>(&sW[i][kcol4]) =
                    pack_h2(__float2half(kv.x * sc), __float2half(kv.y * sc));
                *reinterpret_cast<uint32_t*>(&sW[i][kcol4 + 2]) =
                    pack_h2(__float2half(kv.z * sc), __float2half(kv.w * sc));
            } else {
                *reinterpret_cast<uint2*>(&sW[i][kcol4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();
#    pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = kw0 + mt * 16;
#    pragma unroll
            for (int k0 = 0; k0 < kWyM; k0 += 16) {
                const uint32_t av[4] = {
                    pack_h2(sW[k0 + c][m0 + r], sW[k0 + c + 1][m0 + r]),
                    pack_h2(sW[k0 + c][m0 + r + 8], sW[k0 + c + 1][m0 + r + 8]),
                    pack_h2(sW[k0 + c + 8][m0 + r], sW[k0 + c + 9][m0 + r]),
                    pack_h2(sW[k0 + c + 8][m0 + r + 8], sW[k0 + c + 9][m0 + r + 8])};
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t bv[2] = {
                        pack_h2(sU[k0 + c][nt * 8 + r], sU[k0 + c + 1][nt * 8 + r]),
                        pack_h2(sU[k0 + c + 8][nt * 8 + r], sU[k0 + c + 9][nt * 8 + r])};
                    mma_f16(S_reg[mt][nt], av, bv);
                }
            }
        }
        __syncthreads();
    }

#    pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int k0 = kw0 + mt * 16;
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int jc = nt * 8 + c;
            s_ptr[std::int64_t(jc) * key + k0 + r]         = S_reg[mt][nt][0];
            s_ptr[std::int64_t(jc + 1) * key + k0 + r]     = S_reg[mt][nt][1];
            s_ptr[std::int64_t(jc) * key + k0 + r + 8]     = S_reg[mt][nt][2];
            s_ptr[std::int64_t(jc + 1) * key + k0 + r + 8] = S_reg[mt][nt][3];
        }
    }
}

__global__ void __launch_bounds__(128)
    wy3_tc_kernel(Delta d, const Record* __restrict__ records, const float* __restrict__ U_buf,
                  const float* __restrict__ G_buf, const float* __restrict__ O_buf, int pass_off,
                  int pass_len) {
    const int ci = int(blockIdx.x), h = int(blockIdx.y);
    const int tid = int(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int ts   = pass_off + ci * kWyC;
    const int clen = min(kWyC, pass_len - ci * kWyC);
    if (clen <= 0) { return; }
    const int mlen = clen * 3;

    __shared__ __half sQ[kWyC][key + 8];
    __shared__ __half sK[kWyM][key + 8];
    __shared__ __half sP[kWyC][kWyM + 8];
    __shared__ float sG[kWyM];

    for (int t = 0; t < kWyC; ++t) {
        if (t < clen) {
            const std::int64_t th = std::int64_t(ts + t) * heads + h;
            const float qs        = records[th].qn * kSqrtKey;
            sQ[t][tid]            = __float2half(get(d.q, th * key + tid) * qs);
        } else {
            sQ[t][tid] = __float2half(0.f);
        }
    }
    for (int i = 0; i < kWyM; ++i) {
        if (i < mlen) {
            const int t = ts + i / 3, x = i % 3;
            const std::int64_t th = std::int64_t(t) * heads + h;
            const float inv       = rec_inv(records[th], x);
            sK[i][tid]            = __float2half(get(d.k, (th * 3 + x) * key + tid) * inv);
        } else {
            sK[i][tid] = __float2half(0.f);
        }
    }
    if (tid < kWyM) { sG[tid] = G_buf[(std::int64_t(ci) * heads + h) * kWyM + tid]; }
    __syncthreads();

    // 1. P[16][48] = inv_sqrt(key) * exp(G_q - G_k) * (Q_unit @ K_unit^T) causally masked
    for (int nt = wid; nt < kWyM / 8; nt += 4) {
        const int n0 = nt * 8;
        float v0[4] = {};
#    pragma unroll
        for (int k0 = 0; k0 < key; k0 += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sQ[r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sQ[r + 8][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sQ[r][k0 + c + 8]),
                *reinterpret_cast<const uint32_t*>(&sQ[r + 8][k0 + c + 8])};
            const uint32_t bv[2] = {
                *reinterpret_cast<const uint32_t*>(&sK[n0 + r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sK[n0 + r][k0 + c + 8])};
            mma_f16(v0, av, bv);
        }
        auto put = [&](int t, int j, float dot) {
            sP[t][j] = (t < clen && j <= t * 3 + 2)
                           ? __float2half(kInvSqrtKey * expf(sG[t * 3 + 2] - sG[j]) * dot)
                           : __float2half(0.f);
        };
        put(r, n0 + c, v0[0]);
        put(r, n0 + c + 1, v0[1]);
        put(r + 8, n0 + c, v0[2]);
        put(r + 8, n0 + c + 1, v0[3]);
    }
    __syncthreads();

    // 2. Load U_new -> FP16 sK[kWyM][value]
    const float* Uin = U_buf + (std::int64_t(ci) * heads + h) * kWyM * value;
    if (tid < value) {
        for (int i = 0; i < kWyM; ++i) {
            sK[i][tid] = i < mlen ? __float2half(Uin[std::int64_t(i) * value + tid])
                                  : __float2half(0.f);
        }
    }
    __syncthreads();

    // 3. out = BF16(O_inter + P @ U_new)
    for (int nt = wid; nt < value / 8; nt += 4) {
        const int n0 = nt * 8;
        float v0[4] = {};
#    pragma unroll
        for (int k0 = 0; k0 < kWyM; k0 += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sP[r][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sP[r + 8][k0 + c]),
                *reinterpret_cast<const uint32_t*>(&sP[r][k0 + c + 8]),
                *reinterpret_cast<const uint32_t*>(&sP[r + 8][k0 + c + 8])};
            const uint32_t bv[2] = {pack_h2(sK[k0 + c][n0 + r], sK[k0 + c + 1][n0 + r]),
                                    pack_h2(sK[k0 + c + 8][n0 + r], sK[k0 + c + 9][n0 + r])};
            mma_f16(v0, av, bv);
        }
        auto store = [&](int t, int j, float intra) {
            if (t >= clen) { return; }
            const std::int64_t o_at = (std::int64_t(ci * kWyC + t) * heads + h) * value + j;
            const std::int64_t y_at = (std::int64_t(ts + t) * heads + h) * value + j;
            d.out[y_at]             = __float2bfloat16_rn(O_buf[o_at] + intra);
        };
        store(r, n0 + c, v0[0]);
        store(r, n0 + c + 1, v0[1]);
        store(r + 8, n0 + c, v0[2]);
        store(r + 8, n0 + c + 1, v0[3]);
    }
}
#endif

} // namespace

std::size_t span_workspace_bytes(int n) {
    const std::size_t segments = (n + kSegment - 1) / kSegment;
    return 256 + std::max(3 * (segments + 1) * (3072 + 9216 + 4608) * sizeof(B),
                          align256_bytes(std::size_t(n) * heads * sizeof(Record)) +
                              wy_workspace_bytes(n));
}

void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 255) / 256 * 256;
    B* edges        = reinterpret_cast<B*>(base);
    const int segments = (n + kSegment - 1) / kSegment;
    constexpr int kBlocks = kQBlocks + kKBlocks + kVBlocks;
    gdp_prep_save_kernel<<<dim3(kBlocks, segments + 1), 256, 0, stream>>>(d, conv, edges, n);
    gdp_prep_tile_kernel<<<dim3(kBlocks, segments), 256, 0, stream>>>(
        d, l.q_conv, l.k_conv, l.v_conv, edges, conv, n);
    auto* records = reinterpret_cast<Record*>(base);
    record_kernel<<<(n * heads + 7) / 8, 256, 0, stream>>>(d, l.a_log, l.dt, records, n);
#if !defined(NINFER_PRE_SM80_DEVICE)
    const auto tier = ops::current_device_tier();
    // sm89 uses the sequential scan after the WY path produced NaNs in the
    // 130-token large-state regression. WY converts initial FP32 state to FP16
    // before decay; the sequential scan keeps it in FP32. Other targets retain
    // the 3090 dispatch unchanged.
    const bool use_wy = tier == ops::DeviceTier::Blackwell ||
                        (tier == ops::DeviceTier::Ampere &&
                         ops::current_device_compute_capability() != ops::kSm89ComputeCapability);
    if (use_wy) {
        const int plen            = std::min(n, kWyPmax);
        const std::size_t ncp     = std::size_t((plen + kWyC - 1) / kWyC);
        const std::size_t w_bytes = align256_bytes(ncp * heads * kWyM * key * sizeof(__half));
        const std::size_t u_bytes = align256_bytes(ncp * heads * kWyM * value * sizeof(float));
        const std::size_t g_bytes = align256_bytes(ncp * heads * kWyM * sizeof(float));
        auto* scratch =
            reinterpret_cast<std::byte*>(base) +
            align256_bytes(std::size_t(n) * heads * sizeof(Record));
        auto* W_buf = reinterpret_cast<__half*>(scratch);
        auto* U_buf = reinterpret_cast<float*>(scratch + w_bytes);
        auto* G_buf = reinterpret_cast<float*>(scratch + w_bytes + u_bytes);
        auto* O_buf = reinterpret_cast<float*>(scratch + w_bytes + u_bytes + g_bytes);
        for (int p0 = 0; p0 < n; p0 += kWyPmax) {
            const int len = std::min(kWyPmax, n - p0);
            const int nc  = (len + kWyC - 1) / kWyC;
            wy1_tc_kernel<<<dim3(nc, heads), 128, 0, stream>>>(d, records, l.a_log, l.dt, W_buf,
                                                               U_buf, G_buf, p0, len);
            wy2_tc_kernel<<<heads * 4, 128, 0, stream>>>(d, records, W_buf, U_buf, G_buf, state,
                                                         O_buf, p0, len);
            wy3_tc_kernel<<<dim3(nc, heads), 128, 0, stream>>>(d, records, U_buf, G_buf, O_buf, p0,
                                                               len);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    // 16 rows a block while those blocks fit on the SMs at once; 32 when they would not, which
    // halves what the blocks stage.
    const int sms = ops::detail::current_device_multiprocessors(80);
    if (heads * (value / 16) <= sms) {
        scan_kernel<16>
            <<<dim3(heads, value / 16), 16 * kLanes, 0, stream>>>(d, records, state, n);
    } else {
        scan_kernel<32>
            <<<dim3(heads, value / 32), 32 * kLanes, 0, stream>>>(d, records, state, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace nano_detail

namespace upstream_detail {
namespace {

constexpr int kSegment = 64;

// The raw rows before each segment of [history | x], and the last three of it: what a segment's
// first tokens convolve with, taken before the segments overwrite x.
template <int Dim>
__global__ void boundary_kernel(const B* x, const B* past, B* edges, int n) {
    const int begin = min(int(blockIdx.x) * kSegment, n), row = begin - 3 + int(blockIdx.y);
    const auto* from =
        reinterpret_cast<const unsigned*>(row < 0 ? past + (row + 3) * Dim : x + row * Dim);
    auto* to = reinterpret_cast<unsigned*>(edges + (3 * blockIdx.x + blockIdx.y) * Dim);
    for (int i = threadIdx.x; i < Dim / 2; i += blockDim.x) { to[i] = from[i]; }
}

// Block (c, s): 512 channels of segment s, eight tokens of raw rows read ahead of their outputs.
template <int Dim>
__global__ void segment_kernel(B* x, Weight weights, const B* edges, B* past, int n) {
    constexpr int kAhead = 8;
    const int pair = blockIdx.x * 256 + threadIdx.x, segment = blockIdx.y;
    if (pair >= Dim / 2) { return; }
    const int first = segment * kSegment, last = min(n, first + kSegment);
    const auto* edge = reinterpret_cast<const unsigned*>(edges) + pair;
    float2 w[4], u[3];
    const uint4 bits = static_cast<const uint4*>(weights)[pair]; // channel 2 pair, then 2 pair + 1
    const float2 a = pair_of(bits.x), b = pair_of(bits.y), c = pair_of(bits.z), d = pair_of(bits.w);
    w[0] = {a.x, c.x}, w[1] = {a.y, c.y}, w[2] = {b.x, d.x}, w[3] = {b.y, d.y};
#pragma unroll
    for (int i = 0; i < 3; ++i) { u[i] = pair_of(edge[(3 * segment + i) * (Dim / 2)]); }
    auto* rows = reinterpret_cast<unsigned*>(x) + pair;
    for (int t = first; t < last; t += kAhead) {
        unsigned raw[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            raw[i] = t + i < last ? rows[std::int64_t(t + i) * (Dim / 2)] : 0;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float2 z = pair_of(raw[i]);
            const float p  = w[0].x * u[0].x + w[1].x * u[1].x + w[2].x * u[2].x + w[3].x * z.x;
            const float q  = w[0].y * u[0].y + w[1].y * u[1].y + w[2].y * u[2].y + w[3].y * z.y;
            if (t + i < last) {
                rows[std::int64_t(t + i) * (Dim / 2)] = pack(p * sigmoid(p), q * sigmoid(q));
            }
            u[0] = u[1], u[1] = u[2], u[2] = z;
        }
    }
    if (last == n) {
        const int end = (n + kSegment - 1) / kSegment;
        auto* out     = reinterpret_cast<unsigned*>(past) + pair;
#pragma unroll
        for (int i = 0; i < 3; ++i) { out[i * (Dim / 2)] = edge[(3 * end + i) * (Dim / 2)]; }
    }
}

// A token's decay, sigmoid gates and inverse key norms, the inner products of its normalized
// keys and its query's output factor: warp (token, head), four keys a lane.
struct Record {
    float decay, b0, b1, b2, i0, i1, i2, g01, g02, g12, qn, pad;
};
static_assert(sizeof(Record) == 48);

template <class G>
__global__ void record_kernel(Delta d, Weight a_log, Weight dt, Record* records, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= n * G::heads) { return; }
    const int h = w % G::heads;
    float k[3][4], q[4], sums[7] = {};
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const auto* from = reinterpret_cast<const uint2*>(d.k + (std::int64_t(w) * 3 + r) * key);
        const uint2 bits = from[lane];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        k[r][0] = a.x, k[r][1] = a.y, k[r][2] = b.x, k[r][3] = b.y;
    }
    {
        const uint2 bits = reinterpret_cast<const uint2*>(d.q + std::int64_t(w) * key)[lane];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        q[0] = a.x, q[1] = a.y, q[2] = b.x, q[3] = b.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sums[0] += k[0][i] * k[0][i], sums[1] += k[1][i] * k[1][i], sums[2] += k[2][i] * k[2][i];
        sums[3] += k[0][i] * k[1][i], sums[4] += k[0][i] * k[2][i], sums[5] += k[1][i] * k[2][i];
        sums[6] += q[i] * q[i];
    }
#pragma unroll
    for (float& s : sums) { s = warp_sum(s); }
    if (lane) { return; }
    Record r;
    r.decay = decay_of<G>(get(d.decay, w), get(a_log, h), get(dt, h));
    r.b0 = sigmoid(get(d.beta, 3 * w)), r.b1 = sigmoid(get(d.beta, 3 * w + 1));
    r.b2 = sigmoid(get(d.beta, 3 * w + 2));
    r.i0 = rsqrtf(sums[0] + 1e-6f), r.i1 = rsqrtf(sums[1] + 1e-6f), r.i2 = rsqrtf(sums[2] + 1e-6f);
    r.g01 = sums[3] * r.i0 * r.i1, r.g02 = sums[4] * r.i0 * r.i2, r.g12 = sums[5] * r.i1 * r.i2;
    r.qn = rsqrtf(key * (sums[6] + 1e-6f)), r.pad = 0.f;
    records[w] = r;
}

// Block (head, Rows rows of its state): kLanes lanes a row, lane l keeping keys 4 (l + kLanes j)
// + e. kStage tokens at a time wait in shared memory as FP32 (their keys, query, the block's
// targets and their record). The next stage arrives in registers, or directly in shared
// memory for 16 rows on SM120. Each thread consumes its own copies before reusing its slots.
// A token's output is reduced with the next token's dot products.
constexpr int kLanes = 8, kStage = 8, kKeys = key / kLanes;

template <int Rows>
struct Stage {
    float k[kStage][3][key], q[kStage][key], v[kStage][3][Rows];
    Record record[kStage];
};

template <class G, int Rows>
__global__ void __launch_bounds__(Rows* kLanes)
    scan_kernel(Delta d, const Record* records, float* state, int n) {
    constexpr int heads = G::heads, kThreads = Rows * kLanes, kTargets = Rows / 8;
    constexpr int kUnits = 3 * key / 8 + key / 8 + 3 * kTargets + sizeof(Record) / 16; // 16 bytes
    constexpr int kLoads = (kStage * kUnits + kThreads - 1) / kThreads;
    static_assert(Rows % 8 == 0 && sizeof(Stage<Rows>) * 2 <= 48 * 1024);
    __shared__ __align__(16) Stage<Rows> stages[2];
    const int h = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x;
    const int l = tid % kLanes, at = tid / kLanes, row = first + at;
    float s[kKeys];
    auto* own = reinterpret_cast<float4*>(state + (std::int64_t(h) * value + row) * key);
#pragma unroll
    for (int j = 0; j < kKeys / 4; ++j) {
        const float4 f = own[l + kLanes * j];
        s[4 * j] = f.x, s[4 * j + 1] = f.y, s[4 * j + 2] = f.z, s[4 * j + 3] = f.w;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    constexpr bool kAsync = Rows == 16;
#else
    constexpr bool kAsync = false;
#endif
    constexpr int kSlots = kAsync ? kStage * kUnits : 1;
    static_assert(sizeof(Stage<Rows>) * 2 + sizeof(uint4) * kSlots <= 48 * 1024);
    __shared__ uint4 pending[kSlots];
    uint4 loads[kLoads];
    const auto fetch = [&](int stage) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            const int t    = stage * kStage + j;
            if constexpr (!kAsync) { loads[i] = make_uint4(0, 0, 0, 0); }
            if (unit >= kStage * kUnits || t >= n) { continue; }
            const std::int64_t th = std::int64_t(t) * heads + h;
            const uint4* from;
            if (u < 3 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.k + th * 3 * key) + u;
            } else if (u < 4 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.q + th * key) + (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                const B* targets = d.v + (3 * th + x / kTargets) * value + first;
                from = reinterpret_cast<const uint4*>(targets) + x % kTargets;
            } else {
                from = reinterpret_cast<const uint4*>(records + th) + (x - 3 * kTargets);
            }
            if constexpr (kAsync) {
                ops::cp_async<16, ops::Cache::cg>(pending + unit, from);
            } else {
                loads[i] = *from;
            }
        }
    };
    const auto put = [&](Stage<Rows>& z, int stage) {
        if constexpr (kAsync) {
            ops::cp_commit();
            ops::cp_wait<0>();
        }
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            if (unit >= kStage * kUnits) { continue; }
            if constexpr (kAsync) {
                if (stage * kStage + j >= n) { continue; }
            }
            const uint4 w = kAsync ? pending[unit] : loads[i];
            float* to;
            if (u < 3 * key / 8) {
                to = &z.k[j][0][0] + 8 * u;
            } else if (u < 4 * key / 8) {
                to = &z.q[j][0] + 8 * (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                to = &z.v[j][x / kTargets][0] + 8 * (x % kTargets);
            } else {
                reinterpret_cast<uint4*>(&z.record[j])[x - 3 * kTargets] = w;
                continue;
            }
            const float2 a = pair_of(w.x), b = pair_of(w.y), c = pair_of(w.z), e = pair_of(w.w);
            reinterpret_cast<float4*>(to)[0] = make_float4(a.x, a.y, b.x, b.y);
            reinterpret_cast<float4*>(to)[1] = make_float4(c.x, c.y, e.x, e.y);
        }
    };
    float o = 0.f, factor = 0.f; // the last token's unreduced output and its factor
    const auto write = [&](int t) {
        if (l == 0) {
            d.out[(std::int64_t(t) * heads + h) * value + row] = __float2bfloat16_rn(o * factor);
        }
    };
    const auto step = [&](const Stage<Rows>& z, int j, int t) {
        float k0[kKeys], k1[kKeys], k2[kKeys], a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int i = 0; i < kKeys / 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(z.k[j][0])[l + kLanes * i];
            const float4 y = reinterpret_cast<const float4*>(z.k[j][1])[l + kLanes * i];
            const float4 w = reinterpret_cast<const float4*>(z.k[j][2])[l + kLanes * i];
            k0[4 * i] = x.x, k0[4 * i + 1] = x.y, k0[4 * i + 2] = x.z, k0[4 * i + 3] = x.w;
            k1[4 * i] = y.x, k1[4 * i + 1] = y.y, k1[4 * i + 2] = y.z, k1[4 * i + 3] = y.w;
            k2[4 * i] = w.x, k2[4 * i + 1] = w.y, k2[4 * i + 2] = w.z, k2[4 * i + 3] = w.w;
        }
#pragma unroll
        for (int i = 0; i < kKeys; ++i) {
            a0 = fmaf(k0[i], s[i], a0), a1 = fmaf(k1[i], s[i], a1), a2 = fmaf(k2[i], s[i], a2);
        }
#pragma unroll
        for (int m = 1; m < kLanes; m *= 2) {
            a0 += __shfl_xor_sync(0xffffffff, a0, m), a1 += __shfl_xor_sync(0xffffffff, a1, m);
            a2 += __shfl_xor_sync(0xffffffff, a2, m), o += __shfl_xor_sync(0xffffffff, o, m);
        }
        if (t > 0) { write(t - 1); }
        const Record& r = z.record[j];
        const float d0 = r.decay * a0 * r.i0, d1 = r.decay * a1 * r.i1, d2 = r.decay * a2 * r.i2;
        const float c0 = r.b0 * (z.v[j][0][at] - d0);
        const float c1 = r.b1 * (z.v[j][1][at] - fmaf(c0, r.g01, d1));
        const float c2 = r.b2 * (z.v[j][2][at] - fmaf(c1, r.g12, fmaf(c0, r.g02, d2)));
        const float e0 = c0 * r.i0, e1 = c1 * r.i1, e2 = c2 * r.i2;
#pragma unroll
        for (int i = 0; i < kKeys; ++i) {
            s[i] = fmaf(e2, k2[i], fmaf(e1, k1[i], fmaf(e0, k0[i], r.decay * s[i])));
        }
        o = 0.f;
#pragma unroll
        for (int i = 0; i < kKeys / 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(z.q[j])[l + kLanes * i];
            o = fmaf(x.x, s[4 * i], o), o = fmaf(x.y, s[4 * i + 1], o);
            o = fmaf(x.z, s[4 * i + 2], o), o = fmaf(x.w, s[4 * i + 3], o);
        }
        factor = r.qn;
    };
    fetch(0);
    put(stages[0], 0);
    __syncthreads();
    for (int stage = 0; stage * kStage < n; ++stage) {
        fetch(stage + 1);
        const auto& z = stages[stage & 1];
#pragma unroll 1
        for (int j = 0, t = stage * kStage; j < kStage && t < n; ++j, ++t) { step(z, j, t); }
        put(stages[(stage + 1) & 1], stage + 1);
        __syncthreads();
    }
#pragma unroll
    for (int m = 1; m < kLanes; m *= 2) { o += __shfl_xor_sync(0xffffffff, o, m); }
    write(n - 1);
#pragma unroll
    for (int j = 0; j < kKeys / 4; ++j) {
        own[l + kLanes * j] = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
    }
}

template <int Dim>
B* convolve(B* x, Weight weights, B* past, B* edges, int n, cudaStream_t stream) {
    const int segments = (n + kSegment - 1) / kSegment;
    boundary_kernel<Dim><<<dim3(segments + 1, 3), 256, 0, stream>>>(x, past, edges, n);
    segment_kernel<Dim>
        <<<dim3((Dim / 2 + 255) / 256, segments), 256, 0, stream>>>(x, weights, edges, past, n);
    return edges + std::int64_t(3 * (segments + 1)) * Dim;
}

} // namespace

template <class G>
std::size_t span_workspace_bytes(int n) {
    const std::size_t segments = (n + kSegment - 1) / kSegment;
    return 256 + std::max(std::size_t(history<G>) * (segments + 1) * sizeof(B),
                          std::size_t(n) * G::heads * sizeof(Record));
}

template <class G>
void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    constexpr int q = G::heads * key, k = 3 * q, v = 3 * G::heads * value;
    const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 255) / 256 * 256;
    B* edges        = reinterpret_cast<B*>(base);
    edges           = convolve<q>(d.q, l.q_conv, conv, edges, n, stream);
    edges           = convolve<k>(d.k, l.k_conv, conv + 3 * q, edges, n, stream);
    (void)convolve<v>(d.v, l.v_conv, conv + 3 * (q + k), edges, n, stream);
    auto* records = reinterpret_cast<Record*>(base);
    record_kernel<G><<<(n * G::heads + 7) / 8, 256, 0, stream>>>(d, l.a_log, l.dt, records, n);
    // 16 rows a block while those blocks fit on the SMs at once; 32 when they would not, which
    // halves what the blocks stage.
    const int sms = ops::detail::current_device_multiprocessors(80);
    if (G::heads * (value / 16) <= sms) {
        scan_kernel<G, 16>
            <<<dim3(G::heads, value / 16), 16 * kLanes, 0, stream>>>(d, records, state, n);
    } else {
        scan_kernel<G, 32>
            <<<dim3(G::heads, value / 32), 32 * kLanes, 0, stream>>>(d, records, state, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

template std::size_t span_workspace_bytes<Nano>(int);
template std::size_t span_workspace_bytes<Flash>(int);
template void delta_spans<Nano>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);
template void delta_spans<Flash>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);

} // namespace upstream_detail

template <class G>
std::size_t span_workspace_bytes(int n) {
    if constexpr (std::is_same_v<G, Nano>) {
        return nano_detail::span_workspace_bytes(n);
    } else {
        return upstream_detail::span_workspace_bytes<G>(n);
    }
}

template <class G>
void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    if constexpr (std::is_same_v<G, Nano>) {
        nano_detail::delta_spans(l, d, conv, state, workspace, n, stream);
    } else {
        upstream_detail::delta_spans<G>(l, d, conv, state, workspace, n, stream);
    }
}

template std::size_t span_workspace_bytes<Nano>(int);
template std::size_t span_workspace_bytes<Flash>(int);
template void delta_spans<Nano>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);
template void delta_spans<Flash>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);

} // namespace ninfer::models::mistral5::kernels

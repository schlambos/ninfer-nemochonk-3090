#pragma once

// Live-length QSA selection adapted from QEngine v2.7.3 f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd,
// src/models/qfn/kernels/attention_indexer_live.cuh (k_idx_sel_h, k_idx_sel1c and their exact
// selection helpers), and radix_kth/radix_digit_w from kernels/attention_indexer.cuh.
//
// MIT License
//
// Copyright (c) 2026 Krzysztof Jagus
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
// BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// NBV adaptation: selection consumes the existing order_key words rather than recomputing scores,
// uses NBV's first-position/capacity contract and 512-block output, and keeps lower-index ties.
// The histogram has 1,024 bins (32 per octave); only its threshold bin is ranked exactly. A radix
// pass over the row remains the exact fallback when that bin or the ordered list overflows.

constexpr int kQsaLiveBins = 1024;
constexpr int kQsaLiveList = 1024;
constexpr int kQsaLiveHistThreads = 256;
constexpr int kQsaLiveListThreads = 1024;
constexpr int kQsaLiveListRound = 4096;

struct alignas(16) QsaLiveHistState {
    unsigned hist[kQsaLiveBins];
    unsigned arr, fill, full, done, thr, pad[3];
    unsigned list[kQsaLiveList];
};

static_assert(sizeof(QsaLiveHistState) % sizeof(unsigned) == 0);

__host__ __device__ constexpr std::size_t qsa_live_hist_smem(int capacity, int groups) {
    return groups > 0 ? ((static_cast<std::size_t>(capacity) + groups - 1) / groups + 8) *
                           sizeof(unsigned)
                      : 0;
}

__device__ __forceinline__ int qsa_live_bin(unsigned key) {
    return min(max(static_cast<int>(key >> 18) - (0x2000 + (127 - 12) * 32), 0),
               kQsaLiveBins - 1);
}

__device__ __forceinline__ unsigned qsa_live_volatile(const unsigned* word) {
    unsigned value;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}

__device__ __forceinline__ void qsa_live_sleep(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void)ns;
#endif
}

// The digit and remainder of the k-th largest key in a 256-bin histogram, by warp zero.
__device__ __forceinline__ void qsa_live_radix_digit(const unsigned* hist, unsigned k,
                                                      unsigned* s_digit, unsigned* s_rem) {
    const int lane = threadIdx.x & 31;
    unsigned h[8], count = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = hist[255 - 8 * lane - i];
        count += h[i];
    }
    unsigned inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    const unsigned reached = __ballot_sync(0xffffffffu, inclusive >= k);
    const int owner = reached ? __ffs(reached) - 1 : 31;
    if (lane == owner) {
        unsigned before = inclusive - count;
        int digit = 255 - 8 * owner;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            digit = 255 - 8 * owner - i;
            if (digit == 0 || before + h[i] >= k) { break; }
            before += h[i];
        }
        *s_digit = digit;
        *s_rem = k - before;
    }
}

// Four exact radix passes over order keys already materialized by NBV's scoring kernels.
__device__ unsigned qsa_live_radix_kth(const unsigned* __restrict__ keys, int n, int k,
                                       unsigned* hist) {
    unsigned prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) { hist[i] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned key = keys[i];
            if ((key & mask) == prefix) { atomicAdd(&hist[(key >> shift) & 255u], 1u); }
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) { qsa_live_radix_digit(hist, static_cast<unsigned>(k), &s_digit, &s_rem); }
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}

__device__ __forceinline__ unsigned qsa_live_kth_scores(const unsigned* keys, int n,
                                                         unsigned* hist) {
    return qsa_live_radix_kth(keys, n, kTopBlocks, hist);
}

// The r-th largest key in list[0..n), whose bits above hi_bit are equal.
__device__ __forceinline__ unsigned qsa_live_kth_list(const unsigned* list, int n, int r,
                                                       int hi_bit, unsigned* shared) {
    for (int i = threadIdx.x; i < n; i += kQsaLiveHistThreads) { shared[i] = __ldcg(list + i); }
    __syncthreads();
    const unsigned key = threadIdx.x < static_cast<unsigned>(n) ? shared[threadIdx.x] : 0u;
    const bool valid = threadIdx.x < static_cast<unsigned>(n);
    unsigned threshold = hi_bit >= 31 ? 0u : shared[0] >> (hi_bit + 1) << (hi_bit + 1);
    for (int bit = hi_bit; bit >= 0; --bit) {
        const unsigned want = (threshold >> bit) | 1u;
        int count = __syncthreads_count(valid && (key >> bit) == want);
        for (int i = kQsaLiveHistThreads; i < n; i += kQsaLiveHistThreads) {
            const int j = i + threadIdx.x;
            count += __syncthreads_count(j < n && (shared[j] >> bit) == want);
        }
        if (count >= r) {
            threshold |= 1u << bit;
        } else {
            r -= count;
        }
    }
    __syncthreads();
    return threshold;
}

// One live row, partitioned over a resident grid. The caller chooses groups <= the SM count and
// sizes dynamic shared memory from capacity, so every group is nonempty whenever blocks > 512.
__global__ void __launch_bounds__(kQsaLiveHistThreads)
qsa_live_hist_kernel(const int* __restrict__ first, const unsigned* __restrict__ keys_workspace,
                     int capacity, int* __restrict__ selected, int* __restrict__ counts,
                     QsaLiveHistState* __restrict__ states, unsigned* __restrict__ sync) {
    extern __shared__ unsigned keys[];
    __shared__ __align__(16) unsigned hist[kQsaLiveBins];
    __shared__ unsigned ws[8];
    __shared__ int s_a, s_b, s_c;
    __shared__ RadixSelectStorage storage;
    pdl::arch_enter();
    first = pdl::arch_coherent(first);
    keys_workspace = pdl::arch_coherent(keys_workspace);
    const int x = blockIdx.x, groups = gridDim.x, t = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    const unsigned* const row = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    int* const out = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    if (blocks <= kTopBlocks) {
        if (x == 0) { select_row<kQsaLiveHistThreads>(row, blocks, out, counts + t, storage); }
        return;
    }

    QsaLiveHistState& state = states[t];
    unsigned* const ct = sync + static_cast<std::int64_t>(t) * groups;
    const int lo = static_cast<int>(static_cast<long long>(blocks) * x / groups);
    const int n = static_cast<int>(static_cast<long long>(blocks) * (x + 1) / groups) - lo;
    unsigned threshold = 0;
    reinterpret_cast<uint4*>(hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < n; i += kQsaLiveHistThreads) { keys[i] = row[lo + i]; }
    __syncthreads();
    for (int i = tid; i < n; i += kQsaLiveHistThreads) { atomicAdd(&hist[qsa_live_bin(keys[i])], 1u); }
    __syncthreads();
    for (int i = tid; i < kQsaLiveBins; i += kQsaLiveHistThreads) {
        if (hist[i]) { atomicAdd(&state.hist[i], hist[i]); }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(&state.arr, 1u);
        while (qsa_live_volatile(&state.arr) != static_cast<unsigned>(groups)) { qsa_live_sleep(20); }
        __threadfence();
    }
    __syncthreads();

    const uint4 hv = __ldcg(reinterpret_cast<const uint4*>(state.hist) + (255 - tid));
    const unsigned c4 = hv.x + hv.y + hv.z + hv.w;
    unsigned inclusive = c4;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    if (lane == 31) { ws[warp] = inclusive; }
    __syncthreads();
    unsigned before = 0;
    for (int w = 0; w < warp; ++w) { before += ws[w]; }
    const unsigned hi = before + inclusive, low = hi - c4;
    if (low < static_cast<unsigned>(kTopBlocks) && hi >= static_cast<unsigned>(kTopBlocks)) {
        const unsigned counts4[4] = {hv.w, hv.z, hv.y, hv.x};
        unsigned at = low;
        int b = 0;
        while (at + counts4[b] < static_cast<unsigned>(kTopBlocks)) { at += counts4[b++]; }
        s_a = (255 - tid) * 4 + 3 - b;
        s_b = kTopBlocks - static_cast<int>(at);
        s_c = static_cast<int>(counts4[b]);
    }
    __syncthreads();
    const int bin = s_a, rank = s_b, bin_counts = s_c;
    __syncthreads();
    if (bin_counts <= kQsaLiveList) {
        int mine = 0;
        for (int i = tid; i < n; i += kQsaLiveHistThreads) { mine += qsa_live_bin(keys[i]) == bin; }
        if (mine) {
            int at = static_cast<int>(atomicAdd(&state.fill, static_cast<unsigned>(mine)));
            for (int i = tid; i < n; i += kQsaLiveHistThreads) {
                if (qsa_live_bin(keys[i]) == bin) { state.list[at++] = keys[i]; }
            }
            __threadfence();
            atomicAdd(&state.full, static_cast<unsigned>(mine));
        }
        if (tid == 0) {
            while (qsa_live_volatile(&state.full) != static_cast<unsigned>(bin_counts)) {
                qsa_live_sleep(20);
            }
            __threadfence();
        }
        __syncthreads();
        threshold = qsa_live_kth_list(state.list, bin_counts, rank,
                                      bin == 0 || bin == kQsaLiveBins - 1 ? 31 : 17, hist);
    } else {
        if (x == 0) {
            const unsigned value = qsa_live_kth_scores(row, blocks, hist);
            if (tid == 0) {
                state.thr = value;
                __threadfence();
                atomicExch(&state.pad[0], 1u);
            }
            __syncthreads();
            threshold = value;
        } else {
            if (tid == 0) {
                while (qsa_live_volatile(&state.pad[0]) == 0u) { qsa_live_sleep(32); }
                __threadfence();
                s_a = static_cast<int>(__ldcg(&state.thr));
            }
            __syncthreads();
            threshold = static_cast<unsigned>(s_a);
        }
    }

    // The threshold is exact. CTA zero now applies NBV's above-then-equal compaction over the
    // whole row; the other CTAs are done after taking part in the threshold meetings above.
    if (x != 0) { return; }
    select_row_known_threshold<kQsaLiveHistThreads>(row, blocks, threshold, out, counts + t, storage);
    reinterpret_cast<uint4*>(state.hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0) {
        state.arr = state.fill = state.full = state.done = 0;
        state.pad[0] = 0;
    }
    for (int q = tid; q < groups; q += kQsaLiveHistThreads) { ct[q] = 0; }
    __syncthreads();
}

// One CTA per row for verify/prefill widths. A bounded ordered list avoids reading the row through
// all capacity-sized parts; exact radix selection handles a list that ties cannot shrink.
template <int Capacity>
__global__ void __launch_bounds__(kQsaLiveListThreads)
qsa_live_list_kernel(const int* __restrict__ first, const unsigned* __restrict__ keys_workspace,
                     int capacity, int* __restrict__ selected, int* __restrict__ counts) {
    extern __shared__ unsigned list_keys[];
    unsigned* const list_blocks = list_keys + Capacity;
    __shared__ unsigned hist[256];
    __shared__ int wc[33];
    __shared__ RadixSelectStorage storage;
    pdl::arch_enter();
    first = pdl::arch_coherent(first);
    keys_workspace = pdl::arch_coherent(keys_workspace);
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    const unsigned* const row = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    int* const out = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    if (blocks <= kTopBlocks) {
        select_row<kQsaLiveListThreads>(row, blocks, out, counts + t, storage);
        return;
    }

    auto place = [&](int count) {
        int scan = count;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) { scan += other; }
        }
        __syncthreads();
        if (lane == 31) { wc[warp] = scan; }
        __syncthreads();
        if (warp == 0) {
            const int own = wc[lane];
            int at = own;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int other = __shfl_up_sync(0xffffffffu, at, offset);
                if (lane >= offset) { at += other; }
            }
            if (lane == 31) { wc[32] = at; }
            wc[lane] = at - own;
        }
        __syncthreads();
        return wc[warp] + scan - count;
    };

    int n = 0;
    unsigned threshold = 0;
    bool overflow = false;
    uint4 next = make_uint4(0u, 0u, 0u, 0u);
    auto load = [&](int b0) {
        const int i = b0 + 4 * tid;
        uint4 value = make_uint4(0u, 0u, 0u, 0u);
        if (i < blocks) {
            value.x = __ldcg(row + i);
            if (i + 1 < blocks) { value.y = __ldcg(row + i + 1); }
            if (i + 2 < blocks) { value.z = __ldcg(row + i + 2); }
            if (i + 3 < blocks) { value.w = __ldcg(row + i + 3); }
        }
        return value;
    };
    next = load(0);
    for (int b0 = 0; b0 < blocks && !overflow; b0 += kQsaLiveListRound) {
        const uint4 value = next;
        next = load(b0 + kQsaLiveListRound);
        const unsigned keys4[4] = {value.x, value.y, value.z, value.w};
        bool take[4];
        int count = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = b0 + 4 * tid + e;
            take[e] = i < blocks && keys4[e] >= threshold;
            count += take[e];
        }
        int at = n + place(count);
        const int add = wc[32];
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (take[e]) {
                list_keys[at] = keys4[e];
                list_blocks[at] = b0 + 4 * tid + e;
                ++at;
            }
        }
        n += add;
        if (n > Capacity - kQsaLiveListRound && b0 + kQsaLiveListRound < blocks) {
            __syncthreads();
            threshold = qsa_live_radix_kth(list_keys, n, kTopBlocks, hist);
            int kept = 0;
            for (int c0 = 0; c0 < n; c0 += kQsaLiveListThreads) {
                const int i = c0 + tid;
                const unsigned key = i < n ? list_keys[i] : 0u;
                const unsigned block = i < n ? list_blocks[i] : 0u;
                const bool keep = i < n && key >= threshold;
                const int q = kept + place(keep);
                const int total = wc[32];
                __syncthreads();
                if (keep) {
                    list_keys[q] = key;
                    list_blocks[q] = block;
                }
                kept += total;
                __syncthreads();
            }
            n = kept;
            overflow = n > Capacity - kQsaLiveListRound;
        }
    }
    __syncthreads();
    const unsigned edge = overflow ? qsa_live_kth_scores(row, blocks, hist)
                                   : qsa_live_radix_kth(list_keys, n, kTopBlocks, hist);
    select_row_known_threshold<kQsaLiveListThreads>(row, blocks, edge, out, counts + t, storage);
}

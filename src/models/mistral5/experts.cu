// The routed MXFP4 experts of a prompt chunk, with the pairs grouped by expert.
//
// An expert's rows are 17-byte blocks of 32 columns: an E8M0 scale and 32 E2M1 codes, the low
// nibble of code byte j column j and its high nibble column j + 16. Every E2M1 value is exact in
// BF16, so a block enters BF16 m16n8k16 products as its codes. The products of one block start from
// zero, take the block's scale in FP32 and join the row's FP32 sum in column order: a sum depends
// only on its row and its pair, not on the pairs around it.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "core/mxfp4_pal2.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kPairs = 128, kCols = 32, kPitch = kCols + 8, kWarps = 8, kStages = 3;
constexpr int kBlock = 17;

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

__device__ __forceinline__ bool pal2_is_set(const std::uint32_t* mask, int blob, int count,
                                            int e) {
    if (!mask) { return false; }
    const int words = (count + 31) >> 5;
    return ((mask[blob * words + (e >> 5)] >> (e & 31)) & 1u) != 0u;
}

struct Pal2Device {
    bool active;
    bool is_pal1;
    bool raw_scales;
    bool has_esc;
    unsigned palette4;
    unsigned nib_align;
    int w_lo;
    const unsigned char* idx;
    const unsigned char* esc;
    const unsigned char* raw_sc;
    const unsigned char* nib;
    const Mxfp4Pal1Prefix* pal1_prefix;
    const unsigned* pal1_b0;
    const unsigned* pal1_b1;
};

template <int Blocks, int Threads, int Warps>
__device__ __forceinline__ Pal2Device pal2_init(const unsigned char* base, bool is_pal2,
                                                int b_lo, int b_hi, int tid, int warp,
                                                int lane, unsigned* bm_smem,
                                                unsigned* pref_smem,
                                                unsigned* warp_sums) {
    Pal2Device p{false, false, false, false, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                 nullptr, nullptr};
    if (!is_pal2) { return p; }
    p.active = true;
    const unsigned magic = *reinterpret_cast<const unsigned*>(base);
    if (magic == kMxfp4Pal1Magic) {
        p.is_pal1 = true;
        const auto* hdr = reinterpret_cast<const Mxfp4Pal1Header*>(base);
        p.raw_scales    = (hdr->flags & kMxfp4Pal1FlagRaw) != 0u;
        p.palette4      = unsigned(hdr->palette[0]) | (unsigned(hdr->palette[1]) << 8);
        p.nib           = base + mxfp4_pal1_nibble_offset(Blocks, hdr->b1_bits, hdr->esc_count,
                                                          hdr->flags);
        p.nib_align     = unsigned(reinterpret_cast<std::uintptr_t>(p.nib) & 3u);
        if (p.raw_scales) {
            p.raw_sc = base + kMxfp4Pal1HeaderBytes;
            return p;
        }
        p.pal1_prefix = reinterpret_cast<const Mxfp4Pal1Prefix*>(base + mxfp4_pal1_prefix_offset());
        p.pal1_b0     = reinterpret_cast<const unsigned*>(base + mxfp4_pal1_b0_offset(Blocks));
        p.pal1_b1     = reinterpret_cast<const unsigned*>(base + mxfp4_pal1_b1_offset(Blocks));
        p.esc         = base + mxfp4_pal1_escape_offset(Blocks, hdr->b1_bits);
        return p;
    }
    const auto* hdr = reinterpret_cast<const Mxfp4Pal2Header*>(base);
    p.raw_scales    = (hdr->flags & kMxfp4Pal2FlagRaw) != 0u;
    const unsigned esc_count = hdr->esc_count;
    p.has_esc       = !p.raw_scales && esc_count != 0u;
    p.palette4      = unsigned(hdr->palette[0]) | (unsigned(hdr->palette[1]) << 8) |
                 (unsigned(hdr->palette[2]) << 16) | (unsigned(hdr->palette[3]) << 24);
    p.nib       = base + mxfp4_pal2_nibble_offset(Blocks, esc_count, hdr->flags);
    p.nib_align = unsigned(reinterpret_cast<std::uintptr_t>(p.nib) & 3u);
    if (p.raw_scales) {
        p.raw_sc = base + kMxfp4Pal2HeaderBytes;
        return p;
    }
    p.idx = base + mxfp4_pal2_index_offset();
    p.esc = base + mxfp4_pal2_escape_offset(Blocks);
    if (!p.has_esc) { return p; }
    p.w_lo          = b_lo >> 5;
    const int w_hi  = (b_hi + 31) >> 5;
    const int w_cnt = w_hi - p.w_lo;
    const auto* bm  = reinterpret_cast<const unsigned*>(base + mxfp4_pal2_bitmap_offset(Blocks));
    unsigned sum    = 0;
    for (int i = tid; i < p.w_lo; i += Threads) { sum += __popc(bm[i]); }
    sum += __shfl_down_sync(0xffffffffu, sum, 16);
    sum += __shfl_down_sync(0xffffffffu, sum, 8);
    sum += __shfl_down_sync(0xffffffffu, sum, 4);
    sum += __shfl_down_sync(0xffffffffu, sum, 2);
    sum += __shfl_down_sync(0xffffffffu, sum, 1);
    if (lane == 0) { warp_sums[warp] = sum; }
    for (int i = tid; i < w_cnt; i += Threads) { bm_smem[i] = bm[p.w_lo + i]; }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0;
        for (int wi = 0; wi < Warps; ++wi) { acc += warp_sums[wi]; }
        for (int i = 0; i < w_cnt; ++i) {
            pref_smem[i] = acc;
            acc += __popc(bm_smem[i]);
        }
    }
    __syncthreads();
    return p;
}

__device__ __forceinline__ unsigned pal1_decode_one(const Mxfp4Pal1Prefix* prefix,
                                                    const unsigned* b0, const unsigned* b1,
                                                    const unsigned char* esc, unsigned p0,
                                                    unsigned p1, int blk) {
    const int w = blk >> 5;
    const unsigned bw = __ldg(b0 + w);
    const unsigned bit = unsigned(blk) & 31u;
    if (!((bw >> bit) & 1u)) { return p0; }
    const int c = blk >> 9;
    const uint2 pv = __ldg(reinterpret_cast<const uint2*>(prefix + c));
    unsigned add_r1 = 0u;
    for (int wi = (c << 4); wi < w; ++wi) { add_r1 += __popc(__ldg(b0 + wi)); }
    add_r1 += __popc(bw & ((1u << bit) - 1u));
    const unsigned r1 = pv.x + add_r1;
    const unsigned b1w = __ldg(b1 + (r1 >> 5));
    if (!((b1w >> (r1 & 31u)) & 1u)) { return p1; }
    // Count 1-bits in B1[pv.x .. r1).
    unsigned r2 = pv.y;
    const unsigned start_w = pv.x >> 5, end_w = r1 >> 5;
    const unsigned start_b = pv.x & 31u, end_b = r1 & 31u;
    if (start_w == end_w) {
        const unsigned mask = ((1u << end_b) - 1u) & ~((1u << start_b) - 1u);
        r2 += __popc(b1w & mask);
    } else {
        r2 += __popc(__ldg(b1 + start_w) & ~((1u << start_b) - 1u));
        for (unsigned wi = start_w + 1u; wi < end_w; ++wi) { r2 += __popc(__ldg(b1 + wi)); }
        r2 += __popc(b1w & ((1u << end_b) - 1u));
    }
    return __ldg(esc + r2);
}

__device__ __forceinline__ unsigned pal2_scale_at(const Pal2Device& p, int blk,
                                                  const unsigned* bm_smem,
                                                  const unsigned* pref_smem) {
    if (p.raw_scales) { return p.raw_sc[blk]; }
    if (p.is_pal1) {
        return pal1_decode_one(p.pal1_prefix, p.pal1_b0, p.pal1_b1, p.esc, p.palette4 & 0xFFu,
                               (p.palette4 >> 8) & 0xFFu, blk);
    }
    if (p.has_esc) {
        const int rel       = (blk >> 5) - p.w_lo;
        const unsigned word = bm_smem[rel];
        const unsigned bit  = unsigned(blk) & 31u;
        if ((word >> bit) & 1u) {
            const unsigned rank = pref_smem[rel] + __popc(word & ((1u << bit) - 1u));
            return p.esc[rank];
        }
    }
    const unsigned slot = (p.idx[blk >> 2] >> (2u * (unsigned(blk) & 3u))) & 3u;
    return (p.palette4 >> (8u * slot)) & 0xFFu;
}

// Four codes, one a byte of `codes` from bit `shift`, as BF16 pairs.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The low and the high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// Block (row tile, active slot): Rows rows of one expert against its pairs, 128 at a time for 64
// rows and 64 at a time for 128. Thread (row, quarter) unpacks eight codes of its row a step, and
// of the row 64 below in a tile of 128, from two aligned words loaded two steps ahead. Staged, it
// also stores a quarter step of the inputs of a pair, or of two, loaded with them; otherwise the
// inputs arrive in three cp.async stages.
// O(1) parallel load + decode of a PAL1-2level tile's exact E8M0 scales into
// `tile_scales[TileBlocks]`, returning the 16-byte-aligned nibble plane base.
// Uses half-warp (16-lane = 512-block) prefix table lookups with zero global scan loop and zero
// shared-memory scratch.
template <int Blocks, int TileBlocks, int Threads>
__device__ __forceinline__ const unsigned char* pal1_load_tile_scales(
    const unsigned char* expert_base, int b_lo, int tid, unsigned char* tile_scales) {
    constexpr int kTileWords  = TileBlocks >> 5;
    constexpr int kTotalWords = Blocks >> 5;
    static_assert(TileBlocks % 32 == 0 && Blocks % 32 == 0 && Threads % 32 == 0);
    const auto* hdr       = reinterpret_cast<const Mxfp4Pal1Header*>(expert_base);
    const bool raw_scales = (hdr->flags & kMxfp4Pal1FlagRaw) != 0u;
    const auto* nib       = expert_base +
                      mxfp4_pal1_nibble_offset(Blocks, hdr->b1_bits, hdr->esc_count, hdr->flags);
    if (raw_scales) {
        const auto* raw_sc = expert_base + kMxfp4Pal1HeaderBytes + b_lo;
        for (int i = tid; i < TileBlocks; i += Threads) { tile_scales[i] = raw_sc[i]; }
        __syncthreads();
        return nib;
    }
    const unsigned p0  = hdr->palette[0];
    const unsigned p1  = hdr->palette[1];
    const auto* prefix = reinterpret_cast<const Mxfp4Pal1Prefix*>(
        expert_base + mxfp4_pal1_prefix_offset());
    const auto* b0 = reinterpret_cast<const unsigned*>(expert_base + mxfp4_pal1_b0_offset(Blocks));
    const auto* b1 = reinterpret_cast<const unsigned*>(expert_base + mxfp4_pal1_b1_offset(Blocks));
    const auto* esc = expert_base + mxfp4_pal1_escape_offset(Blocks, hdr->b1_bits);

    const int w_lo            = b_lo >> 5;
    const int w_hi            = w_lo + kTileWords;
    const int c0              = b_lo >> 9;
    const int c_end           = ((b_lo + TileBlocks - 1) >> 9) + 1;
    const int half_warps      = Threads >> 4;
    const int my_hw           = tid >> 4;
    const int lane16          = tid & 15;
    const unsigned hw_mask    = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    for (int c = c0 + my_hw; c < c_end; c += half_warps) {
        const uint2 pv         = __ldg(reinterpret_cast<const uint2*>(prefix + c));
        const int w            = (c << 4) + lane16;
        const unsigned b0_word = (w < kTotalWords) ? __ldg(b0 + w) : 0u;
        const unsigned my_c1   = __popc(b0_word);
        unsigned incl1         = my_c1;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const unsigned o = __shfl_up_sync(hw_mask, incl1, off, 16);
            if (lane16 >= off) { incl1 += o; }
        }
        const unsigned r1_start = pv.x + (incl1 - my_c1);
        unsigned b1_win         = 0u;
        if (my_c1 != 0u) {
            const unsigned wi   = r1_start >> 5;
            const unsigned sh   = r1_start & 31u;
            const unsigned lo_w = __ldg(b1 + wi);
            const unsigned hi_w = (sh + my_c1 > 32u) ? __ldg(b1 + wi + 1u) : 0u;
            const unsigned raw  = sh ? __funnelshift_r(lo_w, hi_w, sh) : lo_w;
            b1_win              = (my_c1 == 32u) ? raw : (raw & ((1u << my_c1) - 1u));
        }
        const unsigned my_c2 = __popc(b1_win);
        unsigned incl2       = my_c2;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const unsigned o = __shfl_up_sync(hw_mask, incl2, off, 16);
            if (lane16 >= off) { incl2 += o; }
        }
        if (w >= w_lo && w < w_hi) {
            unsigned r2_pos = pv.y + (incl2 - my_c2);
            unsigned b0_cur = b0_word;
            unsigned b1_cur = b1_win;
            auto* dst       = reinterpret_cast<unsigned*>(tile_scales) + 8 * (w - w_lo);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                unsigned packed = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    unsigned s = p0;
                    if (b0_cur & 1u) {
                        s = (b1_cur & 1u) ? __ldg(esc + r2_pos++) : p1;
                        b1_cur >>= 1;
                    }
                    b0_cur >>= 1;
                    packed |= (s << (8u * b));
                }
                dst[q] = packed;
            }
        }
    }
    __syncthreads();
    return nib;
}

// Parallel load + decode of a PAL2 or PAL1-2level tile's exact E8M0 scales into
// `tile_scales[TileBlocks]`, returning the nibble plane base. Uses `scratch` (>= 2 * Warps words)
// during PAL2 init only; PAL1-2level uses O(1) prefix lookups and zero scratch.
// Marked __noinline__ so scale-header/bitmap setup registers do not inflate narrow_body's
// steady-state FMA loop register count.
template <int Blocks, int TileBlocks, int Threads>
__device__ __noinline__ const unsigned char* pal_load_tile_scales(
    const unsigned char* expert_base, int b_lo, int tid, int warp, int lane,
    unsigned char* tile_scales, unsigned* scratch) {
    if (*reinterpret_cast<const unsigned*>(expert_base) == kMxfp4Pal1Magic) {
        return pal1_load_tile_scales<Blocks, TileBlocks, Threads>(expert_base, b_lo, tid,
                                                                  tile_scales);
    }
    constexpr int kTileWords = TileBlocks >> 5;
    constexpr int kLocalWarps = Threads >> 5;
    static_assert(TileBlocks % 32 == 0 && kTileWords <= Threads);
    const auto* hdr          = reinterpret_cast<const Mxfp4Pal2Header*>(expert_base);
    const bool raw_scales    = (hdr->flags & kMxfp4Pal2FlagRaw) != 0u;
    const unsigned esc_count = hdr->esc_count;
    const auto* nib          = expert_base + mxfp4_pal2_nibble_offset(Blocks, esc_count, hdr->flags);
    if (raw_scales) {
        const auto* raw_sc = expert_base + kMxfp4Pal2HeaderBytes + b_lo;
        for (int i = tid; i < TileBlocks; i += Threads) { tile_scales[i] = raw_sc[i]; }
        __syncthreads();
        return nib;
    }
    const unsigned palette4 = unsigned(hdr->palette[0]) | (unsigned(hdr->palette[1]) << 8) |
                              (unsigned(hdr->palette[2]) << 16) | (unsigned(hdr->palette[3]) << 24);
    const auto* idx_base = expert_base + mxfp4_pal2_index_offset() + (b_lo >> 2);
    if (esc_count == 0u) {
        for (int q = tid; q < TileBlocks / 4; q += Threads) {
            const unsigned b = idx_base[q];
            unsigned packed  = 0u;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                packed |= ((palette4 >> (8u * ((b >> (2 * u)) & 3u))) & 0xFFu) << (8u * u);
            }
            reinterpret_cast<unsigned*>(tile_scales)[q] = packed;
        }
        __syncthreads();
        return nib;
    }
    const int w_lo  = b_lo >> 5;
    const auto* bm  = reinterpret_cast<const unsigned*>(expert_base + mxfp4_pal2_bitmap_offset(Blocks));
    const auto* esc = expert_base + mxfp4_pal2_escape_offset(Blocks);
    unsigned pre    = 0u;
    for (int i = tid; i < w_lo; i += Threads) { pre += __popc(__ldg(bm + i)); }
    pre += __shfl_down_sync(0xffffffffu, pre, 16);
    pre += __shfl_down_sync(0xffffffffu, pre, 8);
    pre += __shfl_down_sync(0xffffffffu, pre, 4);
    pre += __shfl_down_sync(0xffffffffu, pre, 2);
    pre += __shfl_down_sync(0xffffffffu, pre, 1);
    if (lane == 0) { scratch[warp] = pre; }
    const bool in_tile    = tid < kTileWords;
    const unsigned my_bm  = in_tile ? __ldg(bm + w_lo + tid) : 0u;
    const unsigned my_pop = __popc(my_bm);
    unsigned incl         = my_pop;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) { incl += other; }
    }
    if (lane == 31) { scratch[kLocalWarps + warp] = incl; }
    __syncthreads();
    unsigned base_esc = 0u;
#pragma unroll
    for (int wi = 0; wi < kLocalWarps; ++wi) {
        base_esc += scratch[wi];
        if (wi < warp) { base_esc += scratch[kLocalWarps + wi]; }
    }
    unsigned my_rank = base_esc + (incl - my_pop);
    if (in_tile) {
        const uint2 idx8 = *reinterpret_cast<const uint2*>(idx_base + 8 * tid);
        auto* dst        = reinterpret_cast<unsigned*>(tile_scales) + 8 * tid;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const unsigned iw = (w == 0) ? idx8.x : idx8.y;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned ib  = (iw >> (8 * u)) & 0xFFu;
                const unsigned bm4 = (my_bm >> (16 * w + 4 * u)) & 0xFu;
                unsigned packed    = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const unsigned s =
                        ((bm4 >> b) & 1u)
                            ? esc[my_rank++]
                            : ((palette4 >> (8u * ((ib >> (2 * b)) & 3u))) & 0xFFu);
                    packed |= (s << (8u * b));
                }
                dst[4 * w + u] = packed;
            }
        }
    }
    __syncthreads();
    return nib;
}

template <int K, int N, bool Up, int Rows, bool Staged, bool Pal2>
__device__ __forceinline__ void grouped_body(Weight base, const void* const* table, int count,
                                             const int* __restrict__ bounds,
                                             const int* __restrict__ sorted,
                                             const int* __restrict__ active,
                                             const int* __restrict__ active_count,
                                             const B* __restrict__ x, B* __restrict__ y, int routes,
                                             const std::uint32_t* __restrict__ pal2_mask) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    // A tile's pairs, and the sets of 64 rows and of 64 pairs a thread loads.
    constexpr int kTile = kRows * kPairs / Rows, kRowSets = Rows / 64, kPairSets = kTile / 64;
    constexpr int kRowWarps = Rows / 32;
    static_assert(N % Rows == 0 && K % kCols == 0 && K / kCols % 2 == 0 &&
                  kRowWarps * kTile / 32 == kWarps);
    if (int(blockIdx.y) >= *active_count) { return; }
    const int e = active[blockIdx.y];
    if constexpr (Pal2) {
        if (!table || !pal2_is_set(pal2_mask, Up ? 0 : 1, count, e)) { return; }
    } else {
        if (table && pal2_is_set(pal2_mask, Up ? 0 : 1, count, e)) { return; }
    }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    constexpr int kRowBytes = Pal2 ? kSteps * 16 : kStride;
    constexpr int kStepBytes = Pal2 ? 16 : kBlock;
    __shared__ __align__(16) B ws[2][Rows][kPitch];
    __shared__ float scales[2][Rows];
    __shared__ __align__(16) B xs[Staged ? 2 : kStages][kTile][kPitch];
    constexpr bool kTileScales = Pal2 && Staged;
    constexpr bool kPal2Init   = Pal2 && !Staged;
    __shared__ __align__(16) unsigned char tile_scales[kTileScales ? Rows * kSteps : 1];
    __shared__ unsigned pal2_bm[kPal2Init ? 256 : 1];
    __shared__ unsigned pal2_pref[kPal2Init ? 256 : 1];
    __shared__ unsigned pal2_warp[kPal2Init ? kWarps : 1];
    const int begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* expert_base =
        table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
              : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    Pal2Device pal{};
    const unsigned char* w = nullptr;
    if constexpr (kTileScales) {
        const auto* nib = pal_load_tile_scales<N * kSteps, Rows * kSteps, kWarps * 32>(
            expert_base, row0 * kSteps, tid, warp, lane, tile_scales,
            reinterpret_cast<unsigned*>(&ws[0][0][0]));
        w = nib + (row0 + own) * (kSteps * 16) + 4 * quarter;
    } else if constexpr (kPal2Init) {
        pal = pal2_init<N * kSteps, kWarps * 32, kWarps>(
            expert_base, true, row0 * kSteps, (row0 + Rows) * kSteps, tid, warp, lane, pal2_bm,
            pal2_pref, pal2_warp);
        w = pal.nib + (row0 + own) * (kSteps * 16) + 4 * quarter;
    } else {
        w = expert_base + (row0 + own) * kStride + 1 + 4 * quarter;
    }

    struct Codes {
        unsigned low[kRowSets], high[kRowSets], scale[kRowSets];
        uint4 in[kPairSets];
    };

    const B* from[kPairSets];
    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
            const auto* row = w + 64 * r * kRowBytes + step * kStepBytes;
            const auto at   = reinterpret_cast<std::uintptr_t>(row);
            c.low[r]        = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
            c.high[r]       = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
            if (quarter == 0) {
                if constexpr (kTileScales) {
                    c.scale[r] = tile_scales[(64 * r + own) * kSteps + step];
                } else if constexpr (kPal2Init) {
                    c.scale[r] = pal2_scale_at(pal, (row0 + 64 * r + own) * kSteps + step, pal2_bm,
                                               pal2_pref);
                } else {
                    c.scale[r] = row[-1];
                }
            }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols);
            }
        }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
            const auto* at       = w + 64 * r * kRowBytes + step * kStepBytes;
            const unsigned shift = 8 * (unsigned(reinterpret_cast<std::uintptr_t>(at)) & 3);
            const unsigned codes = __funnelshift_rc(c.low[r], c.high[r], shift);
            uint2 a, b;
            codes_bf16(codes, 0, a.x, a.y);
            codes_bf16(codes, 4, b.x, b.y);
            B* row                                            = ws[step & 1][64 * r + own];
            *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
            *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
            if (quarter == 0) { scales[step & 1][64 * r + own] = block_scale(c.scale[r]); }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = c.in[i];
            }
        }
    };
    for (int g = begin; g < end; g += kTile) {
        const int n = min(kTile, end - g);
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            const int p = 64 * i + own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / routes : sorted[g + p]) * K +
                                  8 * quarter
                            : nullptr;
        }
        const auto load = [&](int step) {
            if constexpr (!Staged) {
                if (step < kSteps) {
#    pragma unroll
                    for (int i = 0; i < kPairSets; ++i) {
                        if (from[i]) {
                            ops::cp_async<16, ops::Cache::cg>(
                                &xs[step % kStages][64 * i + own][8 * quarter],
                                from[i] + step * kCols);
                        }
                    }
                }
                ops::cp_commit();
            }
        };
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[Staged ? step & 1 : step % kStages];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_bf16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                  b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            if constexpr (!Staged) { ops::cp_wait<kStages - 2>(); }
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum                 = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

// Four codes, one a byte of `codes` from bit `shift`, as FP16 pairs: every E2M1 value is exact in
// FP16 with a zero low byte.
__device__ __forceinline__ void codes_f16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned high =
        __byte_perm(0x3E3C3800u, 0x46444240u, pick) | (codes & 0x08080808u) << 4;
    a = __byte_perm(high, 0, 0x1404);
    b = __byte_perm(high, 0, 0x3424);
}

// factors[r] for row r of `x` (K BF16 values): the exponent of the power of two that brings the
// row's largest magnitude into [2^14, 2^15), at most 127; 0 for a row of zeros. Times it, every
// value of the row above 2^-31 of the largest is exactly an FP16 value.
template <int K>
__global__ void __launch_bounds__(256) factor_rows_kernel(const B* x, int* factors) {
    static_assert(K % 256 == 0);
    __shared__ unsigned most[8];
    const int t     = threadIdx.x;
    const auto* row = reinterpret_cast<const unsigned short*>(x) + std::int64_t(blockIdx.x) * K;
    unsigned high   = 0;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) { high = max(high, unsigned(row[t + 256 * i]) & 0x7fffu); }
#pragma unroll
    for (int o = 16; o; o >>= 1) { high = max(high, __shfl_xor_sync(0xffffffffu, high, o)); }
    if ((t & 31) == 0) { most[t >> 5] = high; }
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) { high = max(high, most[i]); }
        factors[blockIdx.x] = high ? min(141 - int(high >> 7), 127) : 0;
    }
}

// Turing's tensor cores multiply FP16 operands only (sm75_mma.cuh), so there a prompt's routed
// experts run as grouped_kernel's blocks do on FP16 ones: the codes as FP16 values, and each input
// row (a token's for the up products, a pair's for the down ones) times the power of two of its
// factor_rows_kernel exponent, which the sums give back before the squared ReLU and the BF16
// rounding. Turing has no cp.async: a step's inputs pass through registers two steps ahead, as its
// codes do, into two stages.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(kWarps * 32, 2)
    turing_grouped_kernel(Weight base, const void* const* table, int count,
                          const int* __restrict__ bounds, const int* __restrict__ sorted,
                          const int* __restrict__ active, const int* __restrict__ active_count,
                          const B* __restrict__ x, const int* __restrict__ factors,
                          B* __restrict__ y, int routes) {
#if defined(NINFER_SM75_DEVICE)
    static_assert(N % kRows == 0 && K % kCols == 0 && K / kCols % 2 == 0);
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) __half ws[2][kRows][kPitch];
    __shared__ float scales[2][kRows];
    __shared__ __align__(16) __half xs[2][kPairs][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1, row0 = blockIdx.x * kRows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += (row0 + own) * kStride + 1 + 4 * quarter;

    struct Step {
        unsigned low, high, scale;
        uint4 in[2];
    };

    const B* from[2];
    float factor[2]; // 2^f of the rows from[] reads
    const auto fetch = [&](Step& c, int step) {
        if (step >= kSteps) { return; }
        const auto at = reinterpret_cast<std::uintptr_t>(w + step * kBlock);
        c.low         = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
        c.high        = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
        if (quarter == 0) { c.scale = w[step * kBlock - 1]; }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) { c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols); }
        }
    };
    const auto stash = [&](const Step& c, int step) {
        if (step >= kSteps) { return; }
        const unsigned shift =
            8 * (unsigned(reinterpret_cast<std::uintptr_t>(w + step * kBlock)) & 3);
        const unsigned codes = __funnelshift_rc(c.low, c.high, shift);
        uint2 a, b;
        codes_f16(codes, 0, a.x, a.y);
        codes_f16(codes, 4, b.x, b.y);
        __half* row                                       = ws[step & 1][own];
        *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
        *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
        if (quarter == 0) { scales[step & 1][own] = block_scale(c.scale); }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) {
                uint4 v      = c.in[i];
                unsigned* h  = &v.x;
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 pair = __floats2half2_rn(__uint_as_float(h[j] << 16) * factor[i],
                                                           __uint_as_float(h[j] & 0xffff0000u) *
                                                               factor[i]);
                    h[j] = *reinterpret_cast<const unsigned*>(&pair);
                }
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = v;
            }
        }
    };
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 64 * i + own, r = p < n ? sorted[g + p] / (Up ? routes : 1) : 0;
            from[i]     = p < n ? x + std::int64_t(r) * K + 8 * quarter : nullptr;
            factor[i]   = __uint_as_float(unsigned(factors[r] + 127) << 23);
        }
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step & 1];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_f16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                 b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        const auto advance = [&](Step& next, int step) {
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            stash(next, step + 1);
            fetch(next, step + 3);
            run(step);
        };
        Step even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        stash(even, 0);
        fetch(even, 2);
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            const int r = sorted[g + p], f = factors[Up ? r / routes : r];
            B* out      = y + std::int64_t(r) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum = ldexpf(acc[i / 2][j / 2][2 * (i % 2) + j % 2], -f);
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

template <int K, int N, bool Up, int Rows, bool Staged>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                   const int* __restrict__ sorted, const int* __restrict__ active,
                   const int* __restrict__ active_count, const B* __restrict__ x,
                   B* __restrict__ y, int routes,
                   const std::uint32_t* __restrict__ pal2_mask) {
    grouped_body<K, N, Up, Rows, Staged, false>(base, table, count, bounds, sorted, active,
                                                active_count, x, y, routes, pal2_mask);
}

template <int K, int N, bool Up, int Rows, bool Staged>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_pal2_kernel(Weight base, const void* const* table, int count,
                        const int* __restrict__ bounds, const int* __restrict__ sorted,
                        const int* __restrict__ active, const int* __restrict__ active_count,
                        const B* __restrict__ x, B* __restrict__ y, int routes,
                        const std::uint32_t* __restrict__ pal2_mask) {
    grouped_body<K, N, Up, Rows, Staged, true>(base, table, count, bounds, sorted, active,
                                               active_count, x, y, routes, pal2_mask);
}

// Ampere unified grouped MoE path:
//   - Single launch per projection handles PAL1-2level, PAL2-bitmap, and raw 17B blocks together,
//     eliminating the separate raw-miss kernel launch and its tail wave.
//   - Up uses 128x64 tiles with 16 warps (512 threads, 2 CTAs/SM = 66.7% occupancy, max 2 tiles/CTA
//     with heavy multi-tile chunks scheduled first).
//   - Down uses 64x64 tiles with 8 warps (256 threads, 3 CTAs/SM = 50.0% occupancy, 0 stack spill,
//     1 tile/CTA in expert-contiguous order for L2 weight reuse).
//   - Inner loop fetches (step, step+1) together via coalesced 64-bit nibble loads (32B sector) and
//     128B cache-line activation loads, unpacks via 128-bit STS, and skips the upper 16-pair MMA
//     half uniformly when live_pairs <= 16 while preserving identical per-(row, pair) K reduction.
constexpr int kAmperePairTile     = 64;
constexpr int kAmpereUpMaxTiles   = 2;
constexpr int kAmpereDownMaxTiles = 1;

int ampere_up_tiles(int pairs, int max_experts = experts) {
    return pairs / (kAmperePairTile * kAmpereUpMaxTiles) + std::min(pairs, max_experts);
}

int ampere_down_tiles(int pairs, int max_experts = experts) {
    return pairs / (kAmperePairTile * kAmpereDownMaxTiles) + std::min(pairs, max_experts);
}

__global__ void __launch_bounds__(512)
    build_ampere_tiles_kernel(const int* __restrict__ bounds, int count,
                              int2* __restrict__ up_tiles, int* __restrict__ up_count,
                              int2* __restrict__ dn_tiles, int* __restrict__ dn_count) {
    constexpr int kUpMaxChunk = kAmperePairTile * kAmpereUpMaxTiles;
    __shared__ int sh_up_h[512];
    __shared__ int sh_up_l[512];
    __shared__ int sh_dn[512];
    const int t   = threadIdx.x;
    const int per = (count + 511) / 512, first = t * per, last = min(count, first + per);
    int uh = 0, ul = 0, dc = 0;
    for (int e = first; e < last; ++e) {
        const int b0 = bounds[e], b1 = bounds[e + 1];
        for (int g = b0; g < b1; g += kUpMaxChunk) {
            if (min(kUpMaxChunk, b1 - g) > kAmperePairTile) {
                ++uh;
            } else {
                ++ul;
            }
        }
        dc += (b1 - b0 + kAmperePairTile - 1) / kAmperePairTile;
    }
    sh_up_h[t] = uh;
    sh_up_l[t] = ul;
    sh_dn[t]   = dc;
    __syncthreads();
    for (int o = 1; o < 512; o <<= 1) {
        const int vuh = t >= o ? sh_up_h[t - o] : 0;
        const int vul = t >= o ? sh_up_l[t - o] : 0;
        const int vdn = t >= o ? sh_dn[t - o] : 0;
        __syncthreads();
        sh_up_h[t] += vuh;
        sh_up_l[t] += vul;
        sh_dn[t] += vdn;
        __syncthreads();
    }
    const int total_uh = sh_up_h[511];
    int at_uh          = sh_up_h[t] - uh;
    int at_ul          = total_uh + (sh_up_l[t] - ul);
    int at_dn          = sh_dn[t] - dc;
    for (int e = first; e < last; ++e) {
        const int b0 = bounds[e], b1 = bounds[e + 1];
        for (int g = b0; g < b1; g += kUpMaxChunk) {
            const int len     = min(kUpMaxChunk, b1 - g);
            const int2 packed = make_int2((e & 0xFFFF) | (len << 16), g);
            if (len > kAmperePairTile) {
                up_tiles[at_uh++] = packed;
            } else {
                up_tiles[at_ul++] = packed;
            }
        }
        for (int g = b0; g < b1; g += kAmperePairTile) {
            const int len     = min(kAmperePairTile, b1 - g);
            dn_tiles[at_dn++] = make_int2((e & 0xFFFF) | (len << 16), g);
        }
    }
    if (t == 511) {
        *up_count = total_uh + sh_up_l[511];
        *dn_count = sh_dn[511];
    }
}

template <int K, int N, bool Up, int Rows, int PairTile, int Warps, int MinBlocks>
__global__ void __launch_bounds__(Warps * 32, MinBlocks)
    grouped_ampere_kernel(Weight base, const void* const* __restrict__ table, int count,
                          const int* __restrict__ sorted, const int2* __restrict__ tiles,
                          const int* __restrict__ tile_count, const B* __restrict__ x,
                          B* __restrict__ y, int routes,
                          const std::uint32_t* __restrict__ pal2_mask) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr int kThreads   = Warps * 32;
    constexpr int kOwnSpan   = kThreads / 4;
    constexpr int kRowSets   = Rows / kOwnSpan;
    constexpr int kXOwnSpan  = kThreads / 8;
    constexpr int kXLoads    = (PairTile + kXOwnSpan - 1) / kXOwnSpan;
    constexpr int kPairWarps = PairTile / 32;
    constexpr int kRowWarps  = Warps / kPairWarps;
    constexpr int kWarpRows  = Rows / kRowWarps;
    constexpr int kWarpM16   = kWarpRows / 16;
    constexpr int kSteps     = K / kCols;
    constexpr int kRawStride = kSteps * kBlock;
    constexpr int kPalStride = kSteps * 16;
    static_assert(N % Rows == 0 && K % kCols == 0 && kSteps % 2 == 0);
    static_assert(Rows % kOwnSpan == 0 && PairTile % 32 == 0 && Warps % kPairWarps == 0);
    static_assert(kWarpM16 == 1 || kWarpM16 == 2);

    if (int(blockIdx.y) >= *tile_count) { return; }
    const int2 tg       = tiles[blockIdx.y];
    const int e         = tg.x & 0xFFFF;
    const int chunk_len = tg.x >> 16;
    const int g_base    = tg.y;
    const bool is_pal   = table && pal2_is_set(pal2_mask, Up ? 0 : 1, count, e);

    __shared__ __align__(16) B ws[2][Rows][kPitch];
    __shared__ float scales[2][Rows];
    __shared__ __align__(16) B xs[2][PairTile][kPitch];
    __shared__ __align__(16) unsigned char tile_scales[Rows * kSteps];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3, s_idx = quarter >> 1, half = quarter & 1;
    const int x_own = tid >> 3, x_lane = tid & 7, x_s = x_lane >> 2, x_q = x_lane & 3;

    const auto* expert_base =
        table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
              : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kRawStride;

    const unsigned char* nib_or_raw = expert_base;
    bool aligned8                   = false;
    if (is_pal) {
        nib_or_raw = pal_load_tile_scales<N * kSteps, Rows * kSteps, kThreads>(
            expert_base, row0 * kSteps, tid, warp, lane, tile_scales,
            reinterpret_cast<unsigned*>(&ws[0][0][0]));
        aligned8 = ((reinterpret_cast<std::uintptr_t>(nib_or_raw) & 7u) == 0u);
    }

    struct PairFetch {
        uint2 w64[kRowSets];
        unsigned sc[kRowSets];
        uint4 xin[kXLoads];
    };

    const B* from[kXLoads];

    const auto fetch_pair = [&](PairFetch& pf, int step) {
        if (step >= kSteps) { return; }
        if (aligned8) {
            const auto* w0 = nib_or_raw + (row0 + own) * kPalStride + step * 16 + 8 * quarter;
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                pf.w64[r] = __ldg(reinterpret_cast<const uint2*>(w0 + r * kOwnSpan * kPalStride));
                if (half == 0) {
                    pf.sc[r] = tile_scales[(r * kOwnSpan + own) * kSteps + step + s_idx];
                }
            }
        } else {
            const int rstride = is_pal ? kPalStride : kRawStride;
            const int sbytes  = is_pal ? 16 : kBlock;
            const int lead    = is_pal ? 0 : 1;
            const auto* w0 =
                nib_or_raw + (row0 + own) * rstride + (step + s_idx) * sbytes + lead + 8 * half;
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                const auto* p     = w0 + r * kOwnSpan * rstride;
                const auto at     = reinterpret_cast<std::uintptr_t>(p);
                const unsigned sh = 8u * unsigned(at & 3u);
                const unsigned u0 =
                    __ldg(reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3)));
                const unsigned u1 =
                    __ldg(reinterpret_cast<const unsigned*>((at + 4) & ~std::uintptr_t(3)));
                const unsigned u2 =
                    sh ? __ldg(reinterpret_cast<const unsigned*>((at + 7) & ~std::uintptr_t(3)))
                       : 0u;
                pf.w64[r].x = sh ? __funnelshift_rc(u0, u1, sh) : u0;
                pf.w64[r].y = sh ? __funnelshift_rc(u1, u2, sh) : u1;
                if (half == 0) {
                    pf.sc[r] = is_pal ? tile_scales[(r * kOwnSpan + own) * kSteps + step + s_idx]
                                      : __ldg(p - 1);
                }
            }
        }
#    pragma unroll
        for (int i = 0; i < kXLoads; ++i) {
            if (from[i]) {
                pf.xin[i] = __ldg(reinterpret_cast<const uint4*>(from[i] + step * kCols));
            }
        }
    };

    const auto unpack_pair = [&](const PairFetch& pf) {
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
            uint4 a4, b4;
            codes_bf16(pf.w64[r].x, 0, a4.x, a4.y);
            codes_bf16(pf.w64[r].x, 4, b4.x, b4.y);
            codes_bf16(pf.w64[r].y, 0, a4.z, a4.w);
            codes_bf16(pf.w64[r].y, 4, b4.z, b4.w);
            B* dst                                         = ws[s_idx][r * kOwnSpan + own];
            *reinterpret_cast<uint4*>(dst + 8 * half)      = a4;
            *reinterpret_cast<uint4*>(dst + 16 + 8 * half) = b4;
            if (half == 0) {
                scales[s_idx][r * kOwnSpan + own] = block_scale(pf.sc[r]);
            }
        }
#    pragma unroll
        for (int i = 0; i < kXLoads; ++i) {
            if (from[i]) {
                *reinterpret_cast<uint4*>(&xs[x_s][i * kXOwnSpan + x_own][8 * x_q]) = pf.xin[i];
            }
        }
    };

    for (int off = 0; off < chunk_len; off += PairTile) {
        const int g = g_base + off;
        const int n = min(PairTile, chunk_len - off);
#    pragma unroll
        for (int i = 0; i < kXLoads; ++i) {
            const int p = i * kXOwnSpan + x_own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / routes : sorted[g + p]) * K +
                                  8 * x_lane
                            : nullptr;
        }

        const int live_pairs = n - 32 * wn;
        const bool computes  = live_pairs > 0;
        const bool need_hi16 = live_pairs > 16;

        float acc[kWarpM16][4][4];
#    pragma unroll
        for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
#    pragma unroll
                for (int q = 0; q < 4; ++q) { acc[m][j][q] = 0.f; }
            }
        }

        const auto run_sub = [&](int sub) {
            if (!computes) { return; }
            const auto& a_rows = ws[sub];
            const auto& b_rows = xs[sub];
            unsigned a[2][kWarpM16][4];
#    pragma unroll
            for (int k_idx = 0; k_idx < 2; ++k_idx) {
#    pragma unroll
                for (int m = 0; m < kWarpM16; ++m) {
                    ops::ldmatrix_x4(
                        a[k_idx][m][0], a[k_idx][m][1], a[k_idx][m][2], a[k_idx][m][3],
                        ops::smem_addr(&a_rows[kWarpRows * wm + 16 * m + (lane & 15)]
                                              [16 * k_idx + 8 * (lane >> 4)]));
                }
            }
            {
                float part[kWarpM16][2][4] = {};
#    pragma unroll
                for (int k_idx = 0; k_idx < 2; ++k_idx) {
                    unsigned b01[2][2];
                    ops::ldmatrix_x4(
                        b01[0][0], b01[0][1], b01[1][0], b01[1][1],
                        ops::smem_addr(&b_rows[32 * wn + (lane & 7) + 8 * (lane >> 4)]
                                              [16 * k_idx + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                    for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto& c = part[m][j];
                            ops::mma_bf16(c[0], c[1], c[2], c[3], a[k_idx][m][0], a[k_idx][m][1],
                                          a[k_idx][m][2], a[k_idx][m][3], b01[j][0], b01[j][1]);
                        }
                    }
                }
#    pragma unroll
                for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
                    for (int hr = 0; hr < 2; ++hr) {
                        const float sc = scales[sub][kWarpRows * wm + 16 * m + 8 * hr + gid];
#    pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            acc[m][j][2 * hr + 0] =
                                fmaf(part[m][j][2 * hr + 0], sc, acc[m][j][2 * hr + 0]);
                            acc[m][j][2 * hr + 1] =
                                fmaf(part[m][j][2 * hr + 1], sc, acc[m][j][2 * hr + 1]);
                        }
                    }
                }
            }
            if (need_hi16) {
                float part[kWarpM16][2][4] = {};
#    pragma unroll
                for (int k_idx = 0; k_idx < 2; ++k_idx) {
                    unsigned b23[2][2];
                    ops::ldmatrix_x4(
                        b23[0][0], b23[0][1], b23[1][0], b23[1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 + (lane & 7) + 8 * (lane >> 4)]
                                              [16 * k_idx + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                    for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto& c = part[m][j];
                            ops::mma_bf16(c[0], c[1], c[2], c[3], a[k_idx][m][0], a[k_idx][m][1],
                                          a[k_idx][m][2], a[k_idx][m][3], b23[j][0], b23[j][1]);
                        }
                    }
                }
#    pragma unroll
                for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
                    for (int hr = 0; hr < 2; ++hr) {
                        const float sc = scales[sub][kWarpRows * wm + 16 * m + 8 * hr + gid];
#    pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            acc[m][2 + j][2 * hr + 0] =
                                fmaf(part[m][j][2 * hr + 0], sc, acc[m][2 + j][2 * hr + 0]);
                            acc[m][2 + j][2 * hr + 1] =
                                fmaf(part[m][j][2 * hr + 1], sc, acc[m][2 + j][2 * hr + 1]);
                        }
                    }
                }
            }
        };

        PairFetch pf{};
        __syncthreads();
        fetch_pair(pf, 0);
        for (int step = 0; step < kSteps; step += 2) {
            if (step > 0) { __syncthreads(); }
            unpack_pair(pf);
            __syncthreads();
            fetch_pair(pf, step + 2);
            run_sub(0);
            run_sub(1);
        }

        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + kWarpRows * wm + gid;
#    pragma unroll
            for (int m = 0; m < kWarpM16; ++m) {
#    pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    const float sum      = acc[m][j / 2][2 * hr + j % 2];
                    out[16 * m + 8 * hr] = __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
                }
            }
        }
    }
#else
    (void)base;
    (void)table;
    (void)count;
    (void)sorted;
    (void)tiles;
    (void)tile_count;
    (void)x;
    (void)y;
    (void)pal2_mask;
#endif
}

// The same grouping without tensor cores, in FP32. Groups of kSimtPairs pairs of one expert, in
// expert order: (expert, first pair), from one block of 1024 threads.
constexpr int kSimtPairs = 32, kSimtRows = 256, kSimtHalf = 16, kSimtPitch = kSimtPairs + 4;

__global__ void __launch_bounds__(1024)
    simt_groups_kernel(const int* __restrict__ bounds, int count, int2* __restrict__ groups,
                       int* __restrict__ group_count) {
    __shared__ int scan[1024];
    const int t = threadIdx.x, per = (count + 1023) / 1024, first = t * per, last = min(count, first + per);
    int c = 0;
    for (int e = first; e < last; ++e) { c += (bounds[e + 1] - bounds[e] + kSimtPairs - 1) / kSimtPairs; }
    scan[t] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = t >= o ? scan[t - o] : 0;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    int at = scan[t] - c;
    for (int e = first; e < last; ++e) {
        for (int g = bounds[e]; g < bounds[e + 1]; g += kSimtPairs) { groups[at++] = make_int2(e, g); }
    }
    if (t == 1023) { *group_count = scan[t]; }
}

// Block (256-row tile, group): 256 rows of one expert against up to 32 of its pairs. A half step of 16
// columns: thread t unpacks the low or the high nibbles of rows 2 t and 2 t + 1's block into shared
// FP32 weights (every E2M1 value times its scale is exact), and widens four inputs of one pair; lane l
// of warp w then sums rows 4 l ... 4 l + 3 and 128 + 4 l ... 128 + 4 l + 3 against pairs 8 w ... 8 w + 7,
// one FMA a column, in column order. The next half step's codes and inputs are in registers while a
// half step multiplies. A sum depends only on its row and its pair.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128)
    grouped_simt_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                        const int* __restrict__ sorted, const int2* __restrict__ groups,
                        const int* __restrict__ group_count, const B* __restrict__ x,
                        B* __restrict__ y, int routes,
                        const std::uint32_t* __restrict__ pal2_mask) {
    if (int(blockIdx.y) >= *group_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    // Five words hold a block from any of its four alignments; the last block of a row ends its
    // fifth word, so no row is read past its end.
    static_assert(N % kSimtRows == 0 && K % kCols == 0 && kStride % 4 == 0 && kSteps % 4 == 0);
    __shared__ __align__(16) float ws[kSimtHalf][kSimtRows];
    __shared__ __align__(16) float xs[kSimtHalf][kSimtPitch];
    const int2 group = groups[blockIdx.y];
    const int e = group.x, g = group.y, n = min(kSimtPairs, bounds[e + 1] - g);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row0 = blockIdx.x * kSimtRows;
    const auto* expert = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                               : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    const bool is_pal2 = table && pal2_is_set(pal2_mask, Up ? 0 : 1, count, e);
    const bool is_pal1 = is_pal2 && (*reinterpret_cast<const unsigned*>(expert) == kMxfp4Pal1Magic);
    const Mxfp4Pal2Header* pal_hdr =
        (is_pal2 && !is_pal1) ? reinterpret_cast<const Mxfp4Pal2Header*>(expert) : nullptr;
    const Mxfp4Pal1Header* pal1_hdr =
        is_pal1 ? reinterpret_cast<const Mxfp4Pal1Header*>(expert) : nullptr;
    const bool pal_raw =
        is_pal1 ? ((pal1_hdr->flags & kMxfp4Pal1FlagRaw) != 0u)
                : (is_pal2 && ((pal_hdr->flags & kMxfp4Pal2FlagRaw) != 0u));
    const unsigned char* pal_nib =
        is_pal1 ? (expert + mxfp4_pal1_nibble_offset(N * kSteps, pal1_hdr->b1_bits,
                                                     pal1_hdr->esc_count, pal1_hdr->flags))
                : (is_pal2 ? (expert + mxfp4_pal2_nibble_offset(N * kSteps, pal_hdr->esc_count,
                                                                pal_hdr->flags))
                           : nullptr);
    const auto* w = reinterpret_cast<const unsigned*>(expert + std::int64_t(row0 + 2 * tid) * kStride);
    const int own = tid % kSimtPairs, quad = tid / kSimtPairs;
    const uint2* from = nullptr;
    if (own < n) {
        const int at = sorted[g + own];
        from = reinterpret_cast<const uint2*>(x + std::int64_t(Up ? at / routes : at) * K) + quad;
    }
    unsigned words[2][5];
    const auto load = [&](int s) {
        if (is_pal2) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const auto* row = pal_nib + std::int64_t(row0 + 2 * tid + r) * (kSteps * 16) + s * 16;
                const auto aligned_at = reinterpret_cast<std::uintptr_t>(row) & ~std::uintptr_t(3);
                const auto* wp = reinterpret_cast<const unsigned*>(aligned_at);
#pragma unroll
                for (int i = 0; i < 5; ++i) { words[r][i] = __ldg(wp + i); }
            }
            return;
        }
        const int first = kBlock * s / 4;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 5; ++i) { words[r][i] = __ldg(w + r * (kStride / 4) + first + i); }
        }
    };
    load(0);
    uint2 input = from ? __ldg(from) : make_uint2(0, 0);
    float acc[8][8] = {};
    const bool busy = 8 * warp < n;
    for (int s = 0; s < kSteps; ++s) {
        const int skip    = is_pal2 ? int(reinterpret_cast<std::uintptr_t>(pal_nib) & 3u) : (kBlock * s % 4);
        const unsigned sh = is_pal2 ? unsigned(8 * skip) : unsigned(8 * (skip + 1));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                float2 v[2][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    unsigned exp = (words[r][0] >> 8 * skip) & 0xffu;
                    if (is_pal2) {
                        const int blk = (row0 + 2 * tid + r) * kSteps + s;
                        if (is_pal1) {
                            if (pal_raw) {
                                exp = expert[kMxfp4Pal1HeaderBytes + blk];
                            } else {
                                exp = pal1_decode_one(
                                    reinterpret_cast<const Mxfp4Pal1Prefix*>(
                                        expert + mxfp4_pal1_prefix_offset()),
                                    reinterpret_cast<const unsigned*>(
                                        expert + mxfp4_pal1_b0_offset(N * kSteps)),
                                    reinterpret_cast<const unsigned*>(
                                        expert + mxfp4_pal1_b1_offset(N * kSteps)),
                                    expert + mxfp4_pal1_escape_offset(N * kSteps, pal1_hdr->b1_bits),
                                    pal1_hdr->palette[0], pal1_hdr->palette[1], blk);
                            }
                        } else if (pal_raw) {
                            exp = expert[kMxfp4Pal2HeaderBytes + blk];
                        } else {
                            const auto* bm = reinterpret_cast<const unsigned*>(expert + mxfp4_pal2_bitmap_offset(N * kSteps));
                            if ((bm[blk >> 5] >> (blk & 31)) & 1u) {
                                unsigned rank = __popc(bm[blk >> 5] & ((1u << (blk & 31)) - 1u));
                                for (int wi = 0; wi < (blk >> 5); ++wi) { rank += __popc(bm[wi]); }
                                exp = expert[mxfp4_pal2_escape_offset(N * kSteps) + rank];
                            } else {
                                const unsigned slot = (expert[mxfp4_pal2_index_offset() + (blk >> 2)] >> (2u * (unsigned(blk) & 3u))) & 3u;
                                exp = pal_hdr->palette[slot];
                            }
                        }
                    }
                    const float scale = block_scale(exp);
                    unsigned a, b;
                    codes_bf16(__funnelshift_rc(words[r][m], words[r][m + 1], sh), 4 * h, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    v[r][0] = make_float2(p.x * scale, p.y * scale);
                    v[r][1] = make_float2(q.x * scale, q.y * scale);
                }
                *reinterpret_cast<float2*>(&ws[4 * m][2 * tid])     = make_float2(v[0][0].x, v[1][0].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 1][2 * tid]) = make_float2(v[0][0].y, v[1][0].y);
                *reinterpret_cast<float2*>(&ws[4 * m + 2][2 * tid]) = make_float2(v[0][1].x, v[1][1].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 3][2 * tid]) = make_float2(v[0][1].y, v[1][1].y);
            }
            {
                const float2 p = pair_of(input.x), q = pair_of(input.y);
                xs[4 * quad][own] = p.x, xs[4 * quad + 1][own] = p.y;
                xs[4 * quad + 2][own] = q.x, xs[4 * quad + 3][own] = q.y;
            }
            __syncthreads();
            if (const int next = 2 * s + h + 1; next < 2 * kSteps && from) {
                input = __ldg(from + (next >> 1) * (kCols / 4) + (next & 1) * (kSimtHalf / 4));
            }
            if (h == 1 && s + 1 < kSteps) { load(s + 1); }
            if (busy) {
#pragma unroll 4
                for (int k = 0; k < kSimtHalf; ++k) {
                    const float4 w0 = *reinterpret_cast<const float4*>(&ws[k][4 * lane]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&ws[k][128 + 4 * lane]);
                    const float4 a  = *reinterpret_cast<const float4*>(&xs[k][8 * warp]);
                    const float4 b  = *reinterpret_cast<const float4*>(&xs[k][8 * warp + 4]);
                    const float wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const float xr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) { acc[i][r] = fmaf(wr[r], xr[i], acc[i][r]); }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (8 * warp + i >= n) { break; }
        float z[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { z[r] = Up ? expert_relu2(acc[i][r]) : acc[i][r]; }
        B* out = y + std::int64_t(sorted[g + 8 * warp + i]) * N + row0;
        *reinterpret_cast<uint2*>(out + 4 * lane)       = make_uint2(pack(z[0], z[1]), pack(z[2], z[3]));
        *reinterpret_cast<uint2*>(out + 128 + 4 * lane) = make_uint2(pack(z[4], z[5]), pack(z[6], z[7]));
    }
}

// A few pairs, those with an expert (an ID of -1: another stage's pair): block (row tile, pair),
// Tile rows of one expert. Only the block of an expert's first pair in the call computes, for that
// pair and every later one routed to the same expert, two at a time: a tile of the expert's weights
// then leaves memory once a call rather than once a pair (the tokens of a verification route to
// many of the same experts). Thread (row, quarter) holds eight of the row's 32 columns modulo 32 as
// FP32 sums of their own for each pair, which end in one fixed tree; it loads the codes of kAhead
// blocks at a time. The CPU's rows (cpu_rows.h) are these bit for bit: every weight is exact, and
// each sum one fused operation a column.
// FUSED: 0 a plain call; 1 the up half of fused_narrow_kernel (signals `arrived` when done); 2
// its down half (waits on `arrived`, then counts `done` and the last tile resets both flags).
template <int K, int N, bool Up, int Tile, int KAhead, int FUSED, bool Pal = true>
__device__ __forceinline__ void narrow_body(Weight base, const void* const* table, int count,
                                            const int* __restrict__ ids,
                                            const B* __restrict__ x, B* __restrict__ y, int routes,
                                            const std::uint32_t* __restrict__ pal2_mask, int pair,
                                            int tile_block, int pairs, int* arrived, int* finished,
                                            int up_tiles, int down_tiles) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = KAhead, kTile = Tile;
    constexpr int kThreads = kTile * 4, kTogether = 2;
    // A row's kAhead blocks: kWords eight-byte words, at kRowPitch bytes a row in shared memory.
    // The pitch in words is 4 mod 32 (144 B at kAhead 8, 272 B at 16), so the eight rows' four
    // quarters read 32 different banks.
    constexpr int kWords    = kAhead * kBlock / 8;
    constexpr int kRowPitch = (kWords + (kWords & 1)) * 8, kLoads = (8 * kWords + 31) / 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0 && kThreads >= 32 && kTile % 8 == 0 &&
                  kAhead * kBlock % 8 == 0 && kStride % 8 == 0 && kWords * 8 <= kRowPitch &&
                  kRowPitch >= kAhead * 16 + 4 && (kRowPitch / 4) % 32 == 4);
    __shared__ __align__(16) B xs[kTogether][K];
    __shared__ __align__(16) unsigned char staged[kTile / 8][8 * kRowPitch];
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += kThreads) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; } // an earlier pair's block computes this one
    if constexpr (FUSED == 2) {
        // The pair's up tiles signal `arrived` after a release fence; spin (with backoff) for
        // all of them, then acquire. Only the computing blocks wait: an earlier pair's blocks
        // do this pair's work too, and they signal every pair they compute.
        if (tid == 0) {
            while (atomicAdd(&arrived[pair], 0) < up_tiles) { __nanosleep(64); }
            __threadfence();
        }
        __syncthreads();
    }
    if (tid < 32) {
        int c = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q          = first + tid;
            const bool same      = q < pairs && ids[q] == e;
            const unsigned found = __ballot_sync(0xffffffffU, same);
            if (same) { list[c + __popc(found & ((1U << tid) - 1))] = q; }
            c += __popc(found);
        }
        if (!tid) { members = c; }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, own = (tid >> 2) & 7;
    const int row0 = tile_block * kTile, local_row = tid >> 2, row = row0 + local_row,
              quarter = tid & 3;
    const auto* expert_base =
        table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
              : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    constexpr int kTileBlocks = Pal ? (kTile * kSteps) : 1;
    __shared__ __align__(16) unsigned char tile_scales[kTileBlocks];
    __shared__ unsigned pal_scratch[Pal ? (2 * (kThreads / 32)) : 1];
    const bool pal_active = Pal && table && pal2_is_set(pal2_mask, Up ? 0 : 1, count, e);
    const unsigned char* pal_nib = nullptr;
    unsigned pal_nib_align       = 0u;
    if constexpr (Pal) {
        if (pal_active) {
            pal_nib = pal_load_tile_scales<N * kSteps, kTileBlocks, kThreads>(
                expert_base, row0 * kSteps, tid, warp, lane, tile_scales, pal_scratch);
            pal_nib_align = unsigned(reinterpret_cast<std::uintptr_t>(pal_nib) & 3u);
        }
    }
    const bool pal_aligned8  = Pal && pal_active && ((reinterpret_cast<std::uintptr_t>(pal_nib) & 7u) == 0u);
    constexpr int kNibStride = kSteps * 16;
    // A row's kAhead PAL2 blocks are kAhead * 16 nibble bytes: 4 * kAhead words, one more when the
    // nibble stream is not word-aligned. Reuse `next` registers (kLoads * 2 >= kPalLoads).
    constexpr int kPalWords   = 4 * kAhead + 1;
    constexpr int kPalLoads   = (8 * kPalWords + 31) / 32;
    constexpr int kPalU2      = kAhead * 2;
    constexpr int kPalU2Loads = (8 * kPalU2) / 32;
    static_assert(kLoads * 2 >= kPalLoads && (8 * kPalU2) % 32 == 0 && kLoads >= kPalU2Loads);
    const auto* w = expert_base + std::int64_t(row - own) * kStride; // the warp's first row
    const unsigned char* pal_row =
        (Pal && pal_active) ? (pal_nib + std::int64_t(row - own) * kNibStride) : nullptr;
    const auto* w_pal_nib = reinterpret_cast<const unsigned*>(
        reinterpret_cast<std::uintptr_t>(pal_row) & ~std::uintptr_t(3));
    const auto* w_pal8 = reinterpret_cast<const uint2*>(pal_row);
    // For Pal=false (pure raw) keep precomputed offsets in registers; for Pal=true compute raw
    // offsets inside the cold fallback branch so offset arrays never inflate PAL register pressure.
    int source[Pal ? 1 : kLoads], target[Pal ? 1 : kLoads];
    if constexpr (!Pal) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int t = 32 * j + lane, r = t / kWords, word = t % kWords;
            source[j]   = t < 8 * kWords ? r * kStride + 8 * word : -1;
            target[j]   = r * kRowPitch + 8 * word;
        }
    }
    unsigned char* tile = staged[warp];
    uint2 next[kLoads];
    const int pal_words = pal_nib_align ? kPalWords : 4 * kAhead;
    const auto fetch = [&](int first) {
        if constexpr (Pal) {
            if (pal_aligned8) {
#pragma unroll
                for (int j = 0; j < kPalU2Loads; ++j) {
                    const int t = 32 * j + lane, rr = t / kPalU2, ww = t % kPalU2;
                    next[j] = __ldcs(w_pal8 + rr * (kNibStride / 8) + first * 2 + ww);
                }
                return;
            }
            if (pal_active) {
                auto* next_pal = reinterpret_cast<unsigned*>(next);
#pragma unroll
                for (int j = 0; j < kPalLoads; ++j) {
                    const int t = 32 * j + lane;
                    if (t < 8 * kPalWords) {
                        const int rr = t / kPalWords, ww = t % kPalWords;
                        if (ww < pal_words) {
                            next_pal[j] =
                                __ldcs(w_pal_nib + rr * (kNibStride / 4) + first * 4 + ww);
                        }
                    }
                }
                return;
            }
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int t = 32 * j + lane;
                if (t < 8 * kWords) {
                    const int rr = t / kWords, ww = t % kWords;
                    next[j] = __ldcs(reinterpret_cast<const uint2*>(
                        w + rr * kStride + 8 * ww + first * kBlock));
                }
            }
            return;
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) {
                next[j] = __ldcs(reinterpret_cast<const uint2*>(w + source[j] + first * kBlock));
            }
        }
    };
    const auto stash = [&] {
        if constexpr (Pal) {
            if (pal_aligned8) {
#pragma unroll
                for (int j = 0; j < kPalU2Loads; ++j) {
                    const int t = 32 * j + lane, rr = t / kPalU2, ww = t % kPalU2;
                    *reinterpret_cast<uint2*>(tile + rr * kRowPitch + 8 * ww) = next[j];
                }
                return;
            }
            if (pal_active) {
                const auto* next_pal = reinterpret_cast<const unsigned*>(next);
#pragma unroll
                for (int j = 0; j < kPalLoads; ++j) {
                    const int t = 32 * j + lane;
                    if (t < 8 * kPalWords) {
                        const int rr = t / kPalWords, ww = t % kPalWords;
                        if (ww < pal_words) {
                            *reinterpret_cast<unsigned*>(tile + rr * kRowPitch + 4 * ww) = next_pal[j];
                        }
                    }
                }
                return;
            }
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int t = 32 * j + lane;
                if (t < 8 * kWords) {
                    const int rr = t / kWords, ww = t % kWords;
                    *reinterpret_cast<uint2*>(tile + rr * kRowPitch + 8 * ww) = next[j];
                }
            }
            return;
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) { *reinterpret_cast<uint2*>(tile + target[j]) = next[j]; }
        }
    };
    fetch(0);
    for (int done = 0; done < members; done += kTogether) {
        const int now = min(kTogether, members - done);
        for (int g = 0; g < now; ++g) {
            const int p      = list[done + g];
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(Up ? p / routes : p) * K);
            for (int i = tid; i < K / 8; i += kThreads) { reinterpret_cast<uint4*>(xs[g])[i] = from[i]; }
        }
        __syncthreads();
        float acc[kTogether][2][4] = {};
        for (int first = 0; first < kSteps; first += kAhead) {
            stash();
            __syncwarp();
            // The next blocks: this pass's, else the next pairs' first ones.
            if (first + kAhead < kSteps) {
                fetch(first + kAhead);
            } else if (done + kTogether < members) {
                fetch(0);
            }
            const unsigned char* mine = tile + own * kRowPitch;
            const unsigned char* row_scales = Pal ? (tile_scales + local_row * kSteps + first) : nullptr;
            // Unrolled by two only: at kAhead 16 a full unroll takes the down kernel to 253
            // registers (two blocks an SM, from three at 164) in staged-load live ranges.
#pragma unroll 2
            for (int i = 0; i < kAhead; ++i) {
                unsigned codes;
                if constexpr (!Pal) {
                    const int at        = i * kBlock + 1 + 4 * quarter;
                    const unsigned low  = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                    const unsigned high = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                    codes               = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                } else if (pal_aligned8) {
                    codes = *reinterpret_cast<const unsigned*>(mine + i * 16 + 4 * quarter);
                } else {
                    const int at = pal_active
                                       ? (i * 16 + 4 * quarter + int(pal_nib_align))
                                       : (i * kBlock + 1 + 4 * quarter);
                    const unsigned low   = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                    const unsigned high  = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                    codes = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                }
                const unsigned exp =
                    (Pal && pal_active) ? unsigned(row_scales[i]) : unsigned(mine[i * kBlock]);
                const float s = block_scale(exp);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a, b;
                    codes_bf16(codes, 4 * half, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    const float v0 = __fmul_rn(p.x, s), v1 = __fmul_rn(p.y, s),
                                v2 = __fmul_rn(q.x, s), v3 = __fmul_rn(q.y, s);
#pragma unroll
                    for (int g = 0; g < kTogether; ++g) {
                        if (g < now) {
                            const uint2 in = *reinterpret_cast<const uint2*>(
                                &xs[g][(first + i) * kCols + 16 * half + 4 * quarter]);
                            const float2 c = pair_of(in.x), d = pair_of(in.y);
                            acc[g][half][0] = __fmaf_rn(v0, c.x, acc[g][half][0]);
                            acc[g][half][1] = __fmaf_rn(v1, c.y, acc[g][half][1]);
                            acc[g][half][2] = __fmaf_rn(v2, d.x, acc[g][half][2]);
                            acc[g][half][3] = __fmaf_rn(v3, d.y, acc[g][half][3]);
                        }
                    }
                }
            }
            __syncwarp(); // the next blocks replace these
        }
#pragma unroll
        for (int g = 0; g < kTogether; ++g) {
            float sum = ((acc[g][0][0] + acc[g][1][0]) + (acc[g][0][1] + acc[g][1][1])) +
                        ((acc[g][0][2] + acc[g][1][2]) + (acc[g][0][3] + acc[g][1][3]));
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            if (g < now && !quarter) {
                y[std::int64_t(list[done + g]) * N + row] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
        __syncthreads(); // the next pairs' inputs replace these
    }
    if constexpr (FUSED == 1) {
        __syncthreads(); // every member's rows of this tile are stored
        if (tid == 0) {
            __threadfence(); // release them before the flags
            for (int i = 0; i < members; ++i) { atomicAdd(&arrived[list[i]], 1); }
        }
    } else if constexpr (FUSED == 2) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            // The last down tile of a pair clears both of its flags, so the counters are zero
            // for the next launch (a captured graph replays this kernel on them).
            for (int i = 0; i < members; ++i) {
                const int m = list[i];
                if (atomicAdd(&finished[m], 1) == down_tiles - 1) {
                    atomicExch(&arrived[m], 0);
                    atomicExch(&finished[m], 0);
                }
            }
        }
    }
}

template <int K, int N, bool Up, int Tile = 32, int KAhead = 8, bool Pal = true>
__global__ void __launch_bounds__(Tile * 4)
    narrow_kernel(Weight base, const void* const* table, int count, const int* __restrict__ ids,
                  const B* __restrict__ x, B* __restrict__ y, int routes,
                  const std::uint32_t* __restrict__ pal2_mask) {
    narrow_body<K, N, Up, Tile, KAhead, 0, Pal>(base, table, count, ids, x, y, routes, pal2_mask,
                                                blockIdx.y, blockIdx.x, int(gridDim.y), nullptr,
                                                nullptr, 0, 0);
}

// Cold legacy-PAL2 fallback for narrow_n1_pal1_kernel (keeps PAL1 hot loop at ~56-61 regs / 0 spill
// while preserving 100% bit-exactness for legacy PAL2 bitmap blobs tested in ninfer_pal2_test).
template <int K, int N, bool Up, int Tile>
__device__ __noinline__ void narrow_n1_pal2_fallback(const unsigned char* expert_base,
                                                     const B* __restrict__ xs, B* __restrict__ y,
                                                     unsigned char* tile_scales, int pair, int row0,
                                                     int local_row, int row, int quarter, int tid) {
    constexpr int kSteps     = K / kCols;
    constexpr int kThreads   = Tile * 4;
    constexpr int kNibStride = kSteps * 16;
    __shared__ unsigned pal_scratch[2 * (kThreads / 32)];
    const int warp = tid >> 5, lane = tid & 31;
    const auto* pal_nib = pal_load_tile_scales<N * kSteps, Tile * kSteps, kThreads>(
        expert_base, row0 * kSteps, tid, warp, lane, tile_scales, pal_scratch);
    const unsigned char* row_nib    = pal_nib + std::int64_t(row) * kNibStride;
    const unsigned char* row_scales = tile_scales + local_row * kSteps;
    float acc[2][4]                 = {};
    for (int i = 0; i < kSteps; ++i) {
        const auto* p        = row_nib + i * 16 + 4 * quarter;
        const unsigned codes = unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) |
                               (unsigned(p[3]) << 24);
        const float s = block_scale(unsigned(row_scales[i]));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a, b;
            codes_bf16(codes, 4 * half, a, b);
            const float2 p2 = pair_of(a), q2 = pair_of(b);
            const float v0 = __fmul_rn(p2.x, s), v1 = __fmul_rn(p2.y, s), v2 = __fmul_rn(q2.x, s),
                        v3 = __fmul_rn(q2.y, s);
            const uint2 in =
                *reinterpret_cast<const uint2*>(&xs[i * kCols + 16 * half + 4 * quarter]);
            const float2 c = pair_of(in.x), d = pair_of(in.y);
            acc[half][0] = __fmaf_rn(v0, c.x, acc[half][0]);
            acc[half][1] = __fmaf_rn(v1, c.y, acc[half][1]);
            acc[half][2] = __fmaf_rn(v2, d.x, acc[half][2]);
            acc[half][3] = __fmaf_rn(v3, d.y, acc[half][3]);
        }
    }
    float sum = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) +
                ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3]));
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    if (!quarter) {
        y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
    }
}

// Single-token (n == 1) PAL1-2level narrow expert kernel, adapted from explore-123/t1_inline_gpu.cu
// (narrow_pal1_ref) and narrow_body above. Dropping kTogether=2, pair-dedup SMEM, and runtime raw/
// unaligned branches from the hot K-loop brings Up from 128 regs / 8B stack to ~61 regs / 0 stack
// and Down (Tile=16) from 168-207 regs / 29.8 KB SMEM to ~56 regs / 14.3 KB SMEM / 0 stack (6+
// CTAs/SM on sm_86 -> single wave for all 1..10 active experts). Preserves exact FP32 FMA order
// and BF16 rounding (memcmp == 0 vs narrow_kernel) across PAL1, raw fallback, and legacy PAL2.
template <int K, int N, bool Up, int Tile, int KAhead, int MinBlocks>
__global__ void __launch_bounds__(Tile * 4, MinBlocks)
    narrow_n1_pal1_kernel(const void* const* table, int count, const int* __restrict__ ids,
                          const B* __restrict__ x, B* __restrict__ y, int routes,
                          const std::uint32_t* __restrict__ pal2_mask) {
    constexpr int kSteps      = K / kCols;
    constexpr int kAhead      = KAhead;
    constexpr int kTile       = Tile;
    constexpr int kThreads    = kTile * 4;
    constexpr int kNibStride  = kSteps * 16;
    constexpr int kPalU2      = kAhead * 2;
    constexpr int kPalU2Loads = (8 * kPalU2) / 32;
    constexpr int kRowPitch   = kAhead * 16;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0 && kThreads >= 32 && kTile % 8 == 0 &&
                  (8 * kPalU2) % 32 == 0);
    __shared__ __align__(16) B xs[K];
    __shared__ __align__(16) unsigned char staged[kTile / 8][8 * kRowPitch];
    __shared__ __align__(16) unsigned char tile_scales[kTile * kSteps];

    const int pair = blockIdx.y, tile_block = blockIdx.x;
    const int tid = threadIdx.x, e = ids[pair];
    if (e < 0) { return; }

    const int warp = tid >> 5, lane = tid & 31, own = (tid >> 2) & 7;
    const int row0 = tile_block * kTile, local_row = tid >> 2, row = row0 + local_row,
              quarter       = tid & 3;
    const auto* expert_base = static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e]);
    const bool pal_active   = pal2_is_set(pal2_mask, Up ? 0 : 1, count, e);

    const auto* xfrom =
        reinterpret_cast<const uint4*>(x + std::int64_t(Up ? pair / routes : pair) * K);
    for (int i = tid; i < K / 8; i += kThreads) { reinterpret_cast<uint4*>(xs)[i] = xfrom[i]; }

    if (pal_active) {
        if (*reinterpret_cast<const unsigned*>(expert_base) != kMxfp4Pal1Magic ||
            (reinterpret_cast<std::uintptr_t>(expert_base) & 7u) != 0u) {
            narrow_n1_pal2_fallback<K, N, Up, Tile>(expert_base, xs, y, tile_scales, pair, row0,
                                                    local_row, row, quarter, tid);
            return;
        }
        const auto* pal_nib = pal1_load_tile_scales<N * kSteps, kTile * kSteps, kThreads>(
            expert_base, row0 * kSteps, tid, tile_scales);
        // pal1_load_tile_scales ends with __syncthreads(), making xs visible too.
        if ((reinterpret_cast<std::uintptr_t>(pal_nib) & 7u) != 0u) {
            narrow_n1_pal2_fallback<K, N, Up, Tile>(expert_base, xs, y, tile_scales, pair, row0,
                                                    local_row, row, quarter, tid);
            return;
        }
        const auto* w_pal8 =
            reinterpret_cast<const uint2*>(pal_nib + std::int64_t(row - own) * kNibStride);
        unsigned char* tile = staged[warp];
        uint2 next[kPalU2Loads];
        const auto fetch = [&](int first) {
#pragma unroll
            for (int j = 0; j < kPalU2Loads; ++j) {
                const int t = 32 * j + lane, rr = t / kPalU2, ww = t % kPalU2;
                next[j] = __ldcs(w_pal8 + rr * (kNibStride / 8) + first * 2 + ww);
            }
        };
        const auto stash = [&] {
#pragma unroll
            for (int j = 0; j < kPalU2Loads; ++j) {
                const int t = 32 * j + lane, rr = t / kPalU2, ww = t % kPalU2;
                *reinterpret_cast<uint2*>(tile + rr * kRowPitch + 8 * ww) = next[j];
            }
        };
        fetch(0);
        float acc[2][4] = {};
        for (int first = 0; first < kSteps; first += kAhead) {
            stash();
            __syncwarp();
            if (first + kAhead < kSteps) { fetch(first + kAhead); }
            const unsigned char* mine       = tile + own * kRowPitch;
            const unsigned char* row_scales = tile_scales + local_row * kSteps + first;
#pragma unroll 2
            for (int i = 0; i < kAhead; ++i) {
                const unsigned codes =
                    *reinterpret_cast<const unsigned*>(mine + i * 16 + 4 * quarter);
                const float s = block_scale(unsigned(row_scales[i]));
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a, b;
                    codes_bf16(codes, 4 * half, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    const float v0 = __fmul_rn(p.x, s), v1 = __fmul_rn(p.y, s),
                                v2 = __fmul_rn(q.x, s), v3 = __fmul_rn(q.y, s);
                    const uint2 in = *reinterpret_cast<const uint2*>(
                        &xs[(first + i) * kCols + 16 * half + 4 * quarter]);
                    const float2 c = pair_of(in.x), d = pair_of(in.y);
                    acc[half][0] = __fmaf_rn(v0, c.x, acc[half][0]);
                    acc[half][1] = __fmaf_rn(v1, c.y, acc[half][1]);
                    acc[half][2] = __fmaf_rn(v2, d.x, acc[half][2]);
                    acc[half][3] = __fmaf_rn(v3, d.y, acc[half][3]);
                }
            }
            __syncwarp();
        }
        float sum = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) +
                    ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3]));
        sum += __shfl_xor_sync(0xffffffffU, sum, 1);
        sum += __shfl_xor_sync(0xffffffffU, sum, 2);
        if (!quarter) {
            y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
        }
        return;
    }

    // Raw MXFP4 outlier fallback (kept outside the PAL1 loop so its addressing adds zero regs).
    __syncthreads();
    const auto* rrow = expert_base + std::int64_t(row) * kSteps * kBlock;
    float acc[2][4]  = {};
    for (int i = 0; i < kSteps; ++i) {
        const auto* blk      = rrow + i * kBlock;
        const float s        = block_scale(unsigned(blk[0]));
        const int at         = 1 + 4 * quarter;
        const unsigned codes = unsigned(blk[at]) | (unsigned(blk[at + 1]) << 8) |
                               (unsigned(blk[at + 2]) << 16) | (unsigned(blk[at + 3]) << 24);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a, b;
            codes_bf16(codes, 4 * half, a, b);
            const float2 p = pair_of(a), q = pair_of(b);
            const float v0 = __fmul_rn(p.x, s), v1 = __fmul_rn(p.y, s), v2 = __fmul_rn(q.x, s),
                        v3 = __fmul_rn(q.y, s);
            const uint2 in =
                *reinterpret_cast<const uint2*>(&xs[i * kCols + 16 * half + 4 * quarter]);
            const float2 c = pair_of(in.x), d = pair_of(in.y);
            acc[half][0] = __fmaf_rn(v0, c.x, acc[half][0]);
            acc[half][1] = __fmaf_rn(v1, c.y, acc[half][1]);
            acc[half][2] = __fmaf_rn(v2, d.x, acc[half][2]);
            acc[half][3] = __fmaf_rn(v3, d.y, acc[half][3]);
        }
    }
    float sum = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) +
                ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3]));
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    if (!quarter) {
        y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
    }
}

// One launch a stage: blocks [pair 0's up tiles, pair 0's down tiles, pair 1's, ...]. A down
// block waits for its pair's up tiles on `counters` (`arrived` at counters[p], `done` at
// counters[fused_max_pairs + p], both zero between launches) instead of a kernel boundary, so a
// pair's down products start as soon as its own up products land. Blocks issue in order, so a
// waiting down block's up blocks are already running; and with no cooperative launch the kernel
// stays capturable in a CUDA Graph. The intermediate keeps its exact BF16 write and
// expert_relu2() rounding: the bodies are narrow_kernel's, unchanged.
template <class G>
__global__ void __launch_bounds__(128)
    fused_narrow_kernel(Weight w1, Weight w2, const void* const* table, int count,
                        const int* __restrict__ ids, const B* __restrict__ input,
                        B* __restrict__ intermediate, B* __restrict__ products, int routes,
                        const std::uint32_t* __restrict__ pal2_mask, int* __restrict__ counters,
                        int pairs) {
    constexpr int kUpTiles = G::width / 32, kDownTiles = G::latent / 32;
    constexpr int kSegment = kUpTiles + kDownTiles;
    const int pair = blockIdx.x / kSegment, within = blockIdx.x % kSegment;
    int* arrived  = counters;
    int* finished = counters + fused_max_pairs;
    if (within < kUpTiles) {
        narrow_body<G::latent, G::width, true, 32, 8, 1>(w1, table, count, ids, input,
                                                   intermediate, routes, pal2_mask, pair, within, pairs,
                                                   arrived, finished,
                                                   kUpTiles, kDownTiles);
    } else {
        narrow_body<G::width, G::latent, false, 32, 16, 2>(w2, table, count, ids, intermediate,
                                                     products, routes, pal2_mask, pair,
                                                     within - kUpTiles, pairs,
                                                     arrived, finished, kUpTiles, kDownTiles);
    }
}

// Block p: the CPU's row of pair p, which neither stage of the call computed.
template <class G>
__global__ void take_kernel(const uint4* from, uint4* to, const int* cached, const int* missing,
                            const int* cpu) {
    const int p = blockIdx.x;
    if (!*cpu || cached[p] >= 0 || missing[p] >= 0) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Block p: the row of pair p from another rank's products, where that rank holds its expert.
template <class G>
__global__ void gather_kernel(const uint4* from, uint4* to, const int* ids, int first, int last) {
    const int p = blockIdx.x, e = ids[p];
    if (e < first || e >= last) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Volta's FP32 products of the pairs' rows to BF16, squared ReLU first for the up products.
template <bool Up>
__global__ void volta_round_kernel(const float4* from, uint2* to, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v = from[i];
        if (Up) {
            v = make_float4(expert_relu2(v.x), expert_relu2(v.y), expert_relu2(v.z),
                            expert_relu2(v.w));
        }
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        to[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a),
                           *reinterpret_cast<const unsigned*>(&b));
    }
}

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Volta's part of the workspace after the routing: an FP16 plane of the pairs' inputs, then their
// FP32 products; the down product's plane takes the up products' place.
template <class G>
std::size_t volta_bytes(int pairs) {
    constexpr int latent = G::latent, width = G::width;
    const auto plane = [&](int k) {
        return round256(ops::gguf::moe_matrix_activation_bytes(k, pairs));
    };
    return std::max(plane(latent) + std::size_t(pairs) * width * sizeof(float),
                    plane(width) + std::size_t(pairs) * latent * sizeof(float));
}

// The routed experts on Volta's FP16 tensor cores through the GGUF MoE matrix kernel
// (ggml_bridge_sm70.cuh): each pair's input in an FP16 plane with a power-of-two factor per column,
// the blocks' values in FP16 (every E2M1 value times a scale from 2^-23 to 2^13 is exact there),
// FP32 sums. The table's experts carry the zero tail the MXFP4 decoder reads past a row's last
// block.
template <class G>
void volta_experts(const void* const* table, int count, const ops::gguf::MoeRouting& r, int slots,
                   const B* input, B* intermediate, B* products, std::byte* space, int pairs,
                   int routes, cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    const auto product = [&]<bool Up>(const void* const* experts, int rows, int k, const B* x,
                                      B* out) {
        const auto plan = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, k, false);
        ops::gguf::quantize_moe_matrix_activation(plan, x, r, pairs, Up ? routes : 1, space,
                                                  stream);
        auto* sums = reinterpret_cast<float*>(
            space + round256(ops::gguf::moe_matrix_activation_bytes(k, pairs)));
        const ops::gguf::MoeTable bank{.experts   = experts,
                                       .row_bytes = std::int64_t(k / 32 * kBlock),
                                       .rows      = rows,
                                       .k         = k};
        ops::gguf::moe_matrix_product(ops::gguf::GgmlType::MXFP4, bank, r, slots, pairs, false,
                                      space, sums, stream);
        const std::int64_t quads = std::int64_t(pairs) * rows / 4;
        const int blocks         = int(std::min<std::int64_t>((quads + 255) / 256, 8192));
        volta_round_kernel<Up><<<blocks, 256, 0, stream>>>(reinterpret_cast<const float4*>(sums),
                                                           reinterpret_cast<uint2*>(out), quads);
        CUDA_CHECK(cudaGetLastError());
    };
    product.template operator()<true>(table, width, latent, input, intermediate);
    product.template operator()<false>(table + 3 * count, latent, width, intermediate, products);
}

} // namespace

template <class G>
void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, int routes, cudaStream_t stream) {
    take_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        static_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), cached, missing, cpu);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void gather_rows(const B* rows, B* products, const int* ids, int first, int last, int n,
                 int routes, cudaStream_t stream) {
    gather_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), ids, first, last);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void map_kernel(int* __restrict__ ids, const int* __restrict__ map, int count) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { ids[i] = map[ids[i]]; }
}

} // namespace

void map_ids(int* ids, const int* map, int count, cudaStream_t stream) {
    map_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, map, count);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void narrow_experts(const Layer& l, const void* const* table, int count, const int* ids,
                    const B* input, B* intermediate, B* products, int n, int routes,
                    cudaStream_t stream, bool sparse_stage, const std::uint32_t* pal2_mask,
                    int* fused_counters) {
    constexpr int latent = G::latent, width = G::width;
    // One flag-wait launch for the stage's up and down products (the fused down half keeps the
    // resident stage's 32-row tile, also for a sparse stage). Without counters (or past
    // fused_max_pairs pairs) the two launches below run exactly as before.
    if constexpr (std::is_same_v<G, Nano>) {
        if (fused_counters && n * routes <= fused_max_pairs) {
            constexpr int segment = width / 32 + latent / 32;
            fused_narrow_kernel<G><<<n * routes * segment, 128, 0, stream>>>(
                l.w1, l.w2, table, count, ids, input, intermediate, products, routes, pal2_mask,
                fused_counters, n * routes);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const auto launch_narrow = [&]<bool Pal>() {
        narrow_kernel<latent, width, true, 32, 8, Pal>
            <<<dim3(width / 32, n * routes), 128, 0, stream>>>(
                l.w1, table, count, ids, input, intermediate, routes, pal2_mask);
        // The sparse missing-expert stage has only a few live pairs: spread its down projection
        // across more SMs. The resident stage keeps the wider tile.
        if (n == 1 && sparse_stage) {
            narrow_kernel<width, latent, false, 16, 16, Pal>
                <<<dim3(latent / 16, routes), 64, 0, stream>>>(
                    l.w2, table, count, ids, intermediate, products, routes, pal2_mask);
        } else {
            narrow_kernel<width, latent, false, 32, 16, Pal>
                <<<dim3(latent / 32, n * routes), 128, 0, stream>>>(
                    l.w2, table, count, ids, intermediate, products, routes, pal2_mask);
        }
    };
    if constexpr (std::is_same_v<G, Nano>) {
        if (table && pal2_mask) {
            if (n == 1) {
                // Single-token PAL1 decode: low-register fast path (Tile=32 Up, Tile=16 Down for both
                // resident and sparse stages).
                narrow_n1_pal1_kernel<latent, width, true, 32, 8, 4>
                    <<<dim3(width / 32, routes), 128, 0, stream>>>(
                        table, count, ids, input, intermediate, routes, pal2_mask);
                narrow_n1_pal1_kernel<width, latent, false, 16, 16, 4>
                    <<<dim3(latent / 16, routes), 64, 0, stream>>>(
                        table, count, ids, intermediate, products, routes, pal2_mask);
            } else {
                launch_narrow.template operator()<true>();
            }
        } else {
            launch_narrow.template operator()<false>();
        }
    } else {
        launch_narrow.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

// The SIMT kernels' part of the workspace after the routing: the groups, then their count.
int simt_groups(int pairs) { return pairs / kSimtPairs + std::min(pairs, experts); }

bool simt_tier() {
    const auto tier = ops::current_device_tier();
    return tier != ops::DeviceTier::Ampere && tier != ops::DeviceTier::Blackwell;
}

bool turing_tier() { return ops::current_device_tier() == ops::DeviceTier::Turing; }

// Turing's part of the workspace after the routing: the factors of the tokens' input rows, then
// those of the pairs' up products.
std::size_t turing_bytes(int n, int pairs) {
    return round256(std::size_t(n + pairs) * sizeof(int));
}

template <class G>
std::size_t expert_workspace_bytes(int n, int routes) {
    const int pairs = n * routes;
    const auto tier = ops::current_device_tier();
    const std::size_t simt =
        simt_tier() ? std::size_t(simt_groups(pairs)) * sizeof(int2) + sizeof(int) : 0;
    const std::size_t ampere =
        tier == ops::DeviceTier::Ampere
            ? std::size_t(ampere_up_tiles(pairs) + ampere_down_tiles(pairs)) * sizeof(int2) +
                  2 * sizeof(int)
            : 0;
    return round256(ops::gguf::moe_routing_bytes(experts, pairs)) +
           std::max({ops::current_device_volta() ? volta_bytes<G>(pairs) : std::size_t{0},
                     round256(simt), round256(ampere),
                     tier == ops::DeviceTier::Turing ? turing_bytes(n, pairs) : std::size_t{0}});
}

template <class G>
void grouped_experts(const Layer& l, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast,
                     const std::uint32_t* pal2_mask) {
    constexpr int latent = G::latent, width = G::width;
    const int pairs = n * routes;
    const auto r    = ops::gguf::moe_sort_routes(ids, pairs, count, workspace, stream);
    const int slots = std::min(pairs, count);
    // The fast raw-MXFP4 readers do not accept PAL's compressed representation.
    if (fast && !pal2_mask && ops::current_device_fp8_mma()) {
        e4m3_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                        intermediate, products, n, routes, stream);
        return;
    }
    if (fast && !pal2_mask && ops::current_device_tier() == ops::DeviceTier::Ampere) {
        i8_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                      intermediate, products, n, routes, stream);
        return;
    }
    if (table && !pal2_mask && ops::current_device_volta()) {
        auto* space = static_cast<std::byte*>(workspace) +
                      round256(ops::gguf::moe_routing_bytes(experts, pairs));
        volta_experts<G>(table, count, r, slots, input, intermediate, products, space, pairs, routes,
                         stream);
        return;
    }
    if (turing_tier() && !pal2_mask) {
        auto* factors = reinterpret_cast<int*>(
            static_cast<std::byte*>(workspace) +
            round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        factor_rows_kernel<latent><<<n, 256, 0, stream>>>(input, factors);
        turing_grouped_kernel<latent, width, true>
            <<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
                l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input, factors,
                intermediate, routes);
        factor_rows_kernel<width><<<pairs, 256, 0, stream>>>(intermediate, factors + n);
        turing_grouped_kernel<width, latent, false>
            <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                factors + n, products, routes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!simt_tier()) {
        // Raw and, on Nano, PAL experts take complementary readers of the same grouped geometry.
        const auto run = [&]<bool Staged>() {
            grouped_kernel<latent, width, true, 128, Staged>
                <<<dim3(width / 128, slots), kWarps * 32, 0, stream>>>(
                    l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input,
                    intermediate, routes, pal2_mask);
            if constexpr (std::is_same_v<G, Nano>) {
                if (table && pal2_mask) {
                    grouped_pal2_kernel<latent, width, true, 128, Staged>
                        <<<dim3(width / 128, slots), kWarps * 32, 0, stream>>>(
                            l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input,
                            intermediate, routes, pal2_mask);
                }
            }
            grouped_kernel<width, latent, false, kRows, Staged>
                <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                    products, routes, pal2_mask);
            if constexpr (std::is_same_v<G, Nano>) {
                if (table && pal2_mask) {
                    grouped_pal2_kernel<width, latent, false, kRows, Staged>
                        <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                            l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count,
                            intermediate, products, routes, pal2_mask);
                }
            }
        };
        if (ops::current_device_tier() == ops::DeviceTier::Ampere) {
            if constexpr (std::is_same_v<G, Nano>) {
                const int max_up = ampere_up_tiles(pairs, count);
                const int max_dn = ampere_down_tiles(pairs, count);
                auto* up_tiles   = reinterpret_cast<int2*>(
                    static_cast<std::byte*>(workspace) +
                    round256(ops::gguf::moe_routing_bytes(experts, pairs)));
                auto* dn_tiles = up_tiles + max_up;
                auto* up_cnt   = reinterpret_cast<int*>(dn_tiles + max_dn);
                auto* dn_cnt   = up_cnt + 1;
                build_ampere_tiles_kernel<<<1, 512, 0, stream>>>(r.bounds, count, up_tiles, up_cnt,
                                                                 dn_tiles, dn_cnt);
                grouped_ampere_kernel<latent, width, true, 128, kAmperePairTile, 16, 2>
                    <<<dim3(width / 128, max_up), 16 * 32, 0, stream>>>(
                        l.w1, table, count, r.sorted, up_tiles, up_cnt, input, intermediate, routes,
                        pal2_mask);
                grouped_ampere_kernel<width, latent, false, 64, kAmperePairTile, 8, 3>
                    <<<dim3(latent / 64, max_dn), 8 * 32, 0, stream>>>(
                        l.w2, table, count, r.sorted, dn_tiles, dn_cnt, intermediate, products, routes,
                        pal2_mask);
            } else {
                run.template operator()<true>();
            }
        } else if (ops::current_device_tier() == ops::DeviceTier::Blackwell) {
            run.template operator()<false>();
        } else {
            run.template operator()<true>();
        }
    } else {
        const int most = simt_groups(pairs);
        auto* groups   = reinterpret_cast<int2*>(static_cast<std::byte*>(workspace) +
                                               round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        auto* found    = reinterpret_cast<int*>(groups + most);
        simt_groups_kernel<<<1, 1024, 0, stream>>>(r.bounds, count, groups, found);
        grouped_simt_kernel<latent, width, true><<<dim3(width / kSimtRows, most), 128, 0, stream>>>(
            l.w1, table, count, r.bounds, r.sorted, groups, found, input, intermediate, routes,
            pal2_mask);
        grouped_simt_kernel<width, latent, false><<<dim3(latent / kSimtRows, most), 128, 0, stream>>>(
            l.w2, table, count, r.bounds, r.sorted, groups, found, intermediate, products, routes,
            pal2_mask);
    }
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_EXPERTS(G)                                                                  \
    template void take_rows<G>(const void*, B*, const int*, const int*, const int*, int, int,       \
                               cudaStream_t);                                                       \
    template void gather_rows<G>(const B*, B*, const int*, int, int, int, int, cudaStream_t);       \
    template void narrow_experts<G>(const Layer&, const void* const*, int, const int*, const B*,    \
                                    B*, B*, int, int, cudaStream_t, bool, const std::uint32_t*,     \
                                    int*);                                                          \
    template std::size_t expert_workspace_bytes<G>(int, int);                                       \
    template void grouped_experts<G>(const Layer&, const void* const*, int, const int*,             \
                                     const B*, B*, B*, void*, int, int, cudaStream_t, bool,         \
                                     const std::uint32_t*);
NINFER_MISTRAL5_EXPERTS(Nano)
NINFER_MISTRAL5_EXPERTS(Flash)
#undef NINFER_MISTRAL5_EXPERTS
} // namespace ninfer::models::mistral5::kernels

#pragma once

// What the AVX2 and the AVX-512 rows share, in each one's own unnamed namespace.

#include "core/mxfp4_pal2.h"
#include "models/mistral5/cpu_rows.h"

#include <bit>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

inline float block_scale(std::uint8_t exponent) {
    return exponent ? std::bit_cast<float>(std::uint32_t(exponent) << 23) : 0x1p-127F;
}

struct Pal2View {
    Mxfp4Pal2Header header{};
    Mxfp4Pal1Header pal1_header{};
    bool is_pal1         = false;
    std::uint32_t blocks = 0;
    bool raw_scales      = false;
    const std::uint8_t* indices = nullptr;
    const std::uint8_t* bitmap  = nullptr;
    const std::uint8_t* b0      = nullptr;
    const std::uint8_t* b1      = nullptr;
    const std::uint8_t* escapes = nullptr;
    const std::uint8_t* raw_sc  = nullptr;
    const std::uint8_t* nibbles = nullptr;
    std::uint32_t esc_pos       = 0;
    std::uint32_t r1_pos        = 0;
    std::uint32_t r2_pos        = 0;

    static Pal2View open(const CpuRowsCall& call) {
        Pal2View v;
        if (call.pal2_bytes < 4 || (call.k % 256) != 0) {
            throw std::runtime_error("PAL: invalid blob size or row width");
        }
        std::uint32_t magic = 0;
        std::memcpy(&magic, call.weights, 4);
        const std::uint32_t k_steps = std::uint32_t(call.k / 32);
        const std::uint32_t start   = std::uint32_t(call.begin) * k_steps;
        if (magic == kMxfp4Pal1Magic) {
            if (call.pal2_bytes < sizeof(Mxfp4Pal1Header)) {
                throw std::runtime_error("PAL1: invalid blob size");
            }
            v.is_pal1 = true;
            std::memcpy(&v.pal1_header, call.weights, sizeof(v.pal1_header));
            v.blocks = mxfp4_pal1_blocks_from_stored(v.pal1_header, call.pal2_bytes);
            if (v.blocks == 0) { throw std::runtime_error("PAL1: corrupt header"); }
            if (std::uint32_t(call.end) * k_steps > v.blocks) {
                throw std::runtime_error("PAL1: row range outside blob");
            }
            v.header.palette[0] = v.pal1_header.palette[0];
            v.header.palette[1] = v.pal1_header.palette[1];
            v.raw_scales        = (v.pal1_header.flags & kMxfp4Pal1FlagRaw) != 0;
            v.nibbles           = call.weights +
                        mxfp4_pal1_nibble_offset(v.blocks, v.pal1_header.b1_bits,
                                                 v.pal1_header.esc_count, v.pal1_header.flags);
            if (v.raw_scales) {
                v.raw_sc = call.weights + kMxfp4Pal1HeaderBytes;
            } else {
                v.b0      = call.weights + mxfp4_pal1_b0_offset(v.blocks);
                v.b1      = call.weights + mxfp4_pal1_b1_offset(v.blocks);
                v.escapes = call.weights + mxfp4_pal1_escape_offset(v.blocks, v.pal1_header.b1_bits);
                mxfp4_pal1_prefix_ranks(call.weights, v.pal1_header, start, v.r1_pos, v.r2_pos);
                if (v.r1_pos > v.pal1_header.b1_bits || v.r2_pos > v.pal1_header.esc_count) {
                    throw std::runtime_error("PAL1: rank overflow");
                }
            }
            return v;
        }
        if (call.pal2_bytes < sizeof(Mxfp4Pal2Header)) {
            throw std::runtime_error("PAL2: invalid blob size or row width");
        }
        std::memcpy(&v.header, call.weights, sizeof(v.header));
        v.blocks = mxfp4_pal2_blocks_from_stored(v.header, call.pal2_bytes);
        if (v.blocks == 0) { throw std::runtime_error("PAL2: corrupt header"); }
        v.raw_scales = (v.header.flags & kMxfp4Pal2FlagRaw) != 0;
        v.nibbles    = call.weights +
                    mxfp4_pal2_nibble_offset(v.blocks, v.header.esc_count, v.header.flags);
        if (v.raw_scales) {
            v.raw_sc = call.weights + kMxfp4Pal2HeaderBytes;
        } else {
            v.indices = call.weights + mxfp4_pal2_index_offset();
            v.bitmap  = call.weights + mxfp4_pal2_bitmap_offset(v.blocks);
            v.escapes = call.weights + mxfp4_pal2_escape_offset(v.blocks);
            if (std::uint32_t(call.end) * k_steps > v.blocks) {
                throw std::runtime_error("PAL2: row range outside blob");
            }
            v.esc_pos = mxfp4_pal2_prefix_escapes(v.bitmap, start);
            if (v.esc_pos > v.header.esc_count) {
                throw std::runtime_error("PAL2: escape rank overflow");
            }
        }
        return v;
    }

    inline void decode8(std::uint32_t block_base, __m128i pal_vec, __m128i idx_dup,
                        __m128i idx_mul, __m128i two_bits, std::uint8_t out[8]) {
        if (raw_scales) {
            std::memcpy(out, raw_sc + block_base, 8);
            return;
        }
        if (is_pal1) {
            const std::uint8_t p0     = pal1_header.palette[0];
            const std::uint8_t p1     = pal1_header.palette[1];
            const std::uint64_t fill0 = std::uint64_t(p0) * 0x0101010101010101ULL;
            std::memcpy(out, &fill0, 8);
            unsigned bm8 = b0[block_base >> 3];
            while (bm8) {
                const int bit = __builtin_ctz(bm8);
                bm8 &= bm8 - 1u;
                if (r1_pos >= pal1_header.b1_bits) {
                    throw std::runtime_error("PAL1: b1 rank overrun");
                }
                const bool is_esc = ((b1[r1_pos >> 3] >> (r1_pos & 7u)) & 1u) != 0u;
                ++r1_pos;
                if (is_esc) {
                    if (r2_pos >= pal1_header.esc_count) {
                        throw std::runtime_error("PAL1: escape count overrun");
                    }
                    out[bit] = escapes[r2_pos++];
                } else {
                    out[bit] = p1;
                }
            }
            return;
        }
        std::uint16_t idx16 = 0;
        std::memcpy(&idx16, indices + (block_base >> 2), 2);
        const __m128i bvec = _mm_cvtepu8_epi16(
            _mm_shuffle_epi8(_mm_cvtsi32_si128(int(idx16)), idx_dup));
        const __m128i idx16x =
            _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(bvec, idx_mul), 6), two_bits);
        const __m128i idx8   = _mm_packus_epi16(idx16x, _mm_setzero_si128());
        const __m128i pal_sc = _mm_shuffle_epi8(pal_vec, idx8);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out), pal_sc);
        unsigned bm8 = bitmap[block_base >> 3];
        while (bm8) {
            const int bit = __builtin_ctz(bm8);
            bm8 &= bm8 - 1u;
            if (esc_pos >= header.esc_count) {
                throw std::runtime_error("PAL2: escape count overrun");
            }
            out[bit] = escapes[esc_pos++];
        }
    }
};

// BF16's nearest value, ties to even, as FP32.
inline __m256 to_bf16(__m256 x) {
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i sum  = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7FFF)));
    return _mm256_castsi256_ps(_mm256_and_si256(sum, _mm256_set1_epi32(int(0xFFFF0000U))));
}

// activation.h's expert_relu2, eight values at a time: the same operations in the same order.
// Past e^80 the tanh is 1 whatever the exponential.
inline __m256 expert_relu2(__m256 sum) {
    const auto set   = [](float v) { return _mm256_set1_ps(v); };
    const __m256 one = set(1.0F);
    const __m256 x   = to_bf16(sum);
    const __m256 a   = _mm256_mul_ps(_mm256_max_ps(x, _mm256_setzero_ps()), set(1.0F / 16.0F));
    const __m256 z   = _mm256_mul_ps(a, a);
    __m256 p         = _mm256_fmadd_ps(set(-5.70498872745e-3F), z, set(2.06390887954e-2F));
    p                = _mm256_fmadd_ps(p, z, set(-5.37397155531e-2F));
    p                = _mm256_fmadd_ps(p, z, set(1.33314422036e-1F));
    p                = _mm256_fmadd_ps(p, z, set(-3.33332819422e-1F));
    __m256 t         = _mm256_fmadd_ps(_mm256_mul_ps(p, z), a, a);
    const __m256 far = _mm256_cmp_ps(a, set(0.625F), _CMP_GE_OQ);
    if (_mm256_movemask_ps(far)) {
        const __m256 y  = _mm256_min_ps(_mm256_mul_ps(set(2.0F), a), set(80.0F));
        const __m256 n  = _mm256_round_ps(_mm256_mul_ps(y, set(1.44269504F)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r        = _mm256_fmadd_ps(n, set(-0.693145751953125F), y);
        r               = _mm256_fmadd_ps(n, set(-1.42860677e-6F), r);
        __m256 e        = _mm256_fmadd_ps(set(1.9875691500e-4F), r, set(1.3981999507e-3F));
        e               = _mm256_fmadd_ps(e, r, set(8.3334519073e-3F));
        e               = _mm256_fmadd_ps(e, r, set(4.1665795894e-2F));
        e               = _mm256_fmadd_ps(e, r, set(1.6666665459e-1F));
        e               = _mm256_fmadd_ps(e, r, set(5.0000001201e-1F));
        e               = _mm256_fmadd_ps(e, _mm256_mul_ps(r, r), r);
        e               = _mm256_add_ps(e, one);
        const __m256i k = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
        e               = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(k, 23)));
        const __m256 q  = _mm256_div_ps(set(2.0F), _mm256_add_ps(e, one));
        t               = _mm256_blendv_ps(t, _mm256_sub_ps(one, q), far);
    }
    t = to_bf16(_mm256_mul_ps(set(16.0F), t));
    return _mm256_mul_ps(t, t);
}

// The sum of t[0 .. 16) as the GPU's tree: neighbours, then pairs of them, and so on.
inline float tree(__m256 low, __m256 high) {
    const __m256 pairs = _mm256_hadd_ps(low, high);    // per half: t0+t1, t2+t3, t8+t9, t10+t11
    const __m256 quads = _mm256_hadd_ps(pairs, pairs); // Q0, Q2 | Q1, Q3
    const __m128 eight = _mm_add_ps(_mm256_castps256_ps128(quads), _mm256_extractf128_ps(quads, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(eight, eight));
}

// Rows(...)<C>: the row sums of C columns; then the activation and the BF16 rounding in place.
template <int C, class Row>
void rows(const CpuRowsCall& call, Row&& row) {
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int r = call.begin; r < call.end; ++r) {
        float sums[C];
        row(call.weights + std::int64_t(r) * stride, sums);
        for (int c = 0; c < C; ++c) { call.out[c][r] = sums[c]; }
    }
    for (int c = 0; c < C; ++c) {
        for (int r = call.begin; r < call.end; r += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + r);
            if (call.activate) { x = expert_relu2(x); }
            _mm256_storeu_ps(call.out[c] + r, to_bf16(x));
        }
    }
}

template <int C, class Row>
void rows_indexed(const CpuRowsCall& call, Row&& row) {
    const auto finish = [&](int r, float* sums) {
        alignas(32) float v[8] = {};
        for (int c = 0; c < C; ++c) { v[c] = sums[c]; }
        if (call.activate) { _mm256_store_ps(v, expert_relu2(_mm256_load_ps(v))); }
        _mm256_store_ps(v, to_bf16(_mm256_load_ps(v)));
        for (int c = 0; c < C; ++c) { call.out[c][r] = v[c]; }
    };
    for (int r = call.begin; r < call.end; ++r) {
        float sums[C];
        row(r, sums);
        finish(r, sums);
    }
}

} // namespace
} // namespace ninfer::models::mistral5

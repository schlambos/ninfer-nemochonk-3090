#include "core/device.h"
#include "core/device_buffer.h"
#include "core/mxfp4_pal2.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace m5 = ninfer::models::mistral5;

constexpr std::uint32_t kBlocks   = (m5::Nano::width * m5::Nano::latent) / 32; // 98,304
constexpr std::uint32_t kRawBytes = kBlocks * kMxfp4Pal2BlockBytes; // 1,671,168

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Rng {
    std::uint64_t s;
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return std::uint32_t(s >> 32);
    }
};

std::vector<std::uint8_t> make_blob(std::uint64_t seed, int mode, std::uint32_t target_esc = 0) {
    std::vector<std::uint8_t> out(kRawBytes);
    Rng rng{seed ? seed : 1};
    for (std::uint32_t b = 0; b < kBlocks; ++b) {
        std::uint8_t scale = 120;
        if (mode == 0) { // 0 escapes: exactly 4 exponents
            constexpr std::uint8_t kPal[4] = {118, 119, 120, 121};
            scale = kPal[rng.next() & 3];
        } else if (mode == 1) { // exact target_esc escapes (>16K or alignment stress)
            constexpr std::uint8_t kPal[4] = {118, 119, 120, 121};
            scale = (b < target_esc) ? std::uint8_t(125 + (b % 20)) : kPal[rng.next() & 3];
        } else if (mode == 2) { // raw-scale fallback (> 61,424 escapes)
            scale = std::uint8_t(rng.next() & 0xFFu);
        } else if (mode == 3) { // all +0.0
            scale = 120;
        } else if (mode == 4) { // all -0.0
            scale = 120;
        } else if (mode == 5) { // mixed +0.0 / -0.0 and extremes
            scale = (b % 17 == 0) ? 0 : (b % 19 == 0) ? 255 : std::uint8_t(119 + (b & 3));
        }
        std::uint8_t* p = out.data() + std::size_t(b) * kMxfp4Pal2BlockBytes;
        p[0]            = scale;
        for (int j = 1; j <= 16; ++j) {
            if (mode == 3) {
                p[j] = 0x00;
            } else if (mode == 4) {
                p[j] = 0x88;
            } else if (mode == 5 && j == 1) {
                p[j] = 0x80; // low +0.0, high -0.0
            } else if (mode == 5 && j == 2) {
                p[j] = 0x08; // low -0.0, high +0.0
            } else {
                p[j] = std::uint8_t(rng.next() & 0xFFu);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encode_checked(const std::vector<std::uint8_t>& raw, const char* label,
                                         bool force_raw_scales = false) {
    std::vector<std::uint8_t> wire(mxfp4_pal2_max_bytes(kRawBytes) + 64, 0);
    const std::uint32_t stored =
        mxfp4_pal2_encode(raw.data(), kRawBytes, wire.data(), force_raw_scales);
    expect(stored != 0, label);
    const auto hdr = mxfp4_pal2_header(wire.data(), stored, kRawBytes);
    expect(hdr.has_value(), label);
    if (hdr) {
        expect(hdr->magic == kMxfp4Pal2Magic, "magic == 0x32544C50");
        expect(mxfp4_pal2_blocks_from_stored(*hdr, stored) == kBlocks, "blocks recovered");
    }
    std::vector<std::uint8_t> back(kRawBytes);
    expect(mxfp4_pal2_decode(wire.data(), stored, back.data(), kRawBytes), "decode ok");
    expect(std::memcmp(back.data(), raw.data(), kRawBytes) == 0, "roundtrip memcmp == 0");
    wire.resize(stored);
    return wire;
}

void test_codec_and_invariants() {
    auto b0 = make_blob(1, 0);
    auto w0 = encode_checked(b0, "0 escapes");
    Mxfp4Pal2Header h0{};
    std::memcpy(&h0, w0.data(), sizeof(h0));
    expect(h0.esc_count == 0 && (h0.flags & kMxfp4Pal2FlagRaw) == 0, "0-esc header");
    expect(w0.size() == 36880u + std::size_t(kBlocks) * 16u, "0-esc exact byte size");

    auto b1 = make_blob(2, 1, 20001);
    auto w1 = encode_checked(b1, "20001 escapes");
    Mxfp4Pal2Header h1{};
    std::memcpy(&h1, w1.data(), sizeof(h1));
    expect(h1.esc_count == 20001 && (h1.flags & kMxfp4Pal2FlagRaw) == 0, "20K-esc header");
    expect(w1.size() == 36880u + 20001u + std::size_t(kBlocks) * 16u, "20K-esc exact byte size");

    auto b2 = make_blob(3, 2);
    auto w2 = encode_checked(b2, "raw-scale fallback");
    Mxfp4Pal2Header h2{};
    std::memcpy(&h2, w2.data(), sizeof(h2));
    expect((h2.flags & kMxfp4Pal2FlagRaw) != 0 && h2.esc_count == 0, "fallback bit0 set");
    expect(w2.size() == kRawBytes + 16u, "fallback exact size");

    auto bz0 = make_blob(4, 3);
    auto bz1 = make_blob(5, 4);
    auto bzm = make_blob(6, 5);
    (void)encode_checked(bz0, "all +0.0");
    (void)encode_checked(bz1, "all -0.0");
    (void)encode_checked(bzm, "mixed +0.0/-0.0");

    // Corruption refusals.
    std::vector<std::uint8_t> back(kRawBytes);
    {
        auto bad = w1;
        bad[0] ^= 1;
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "bad magic refused");
    }
    {
        auto bad = w1;
        std::uint32_t too_big = kBlocks + 1;
        std::memcpy(bad.data() + 4, &too_big, 4);
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "esc_count > blocks refused");
    }
    {
        auto bad = w1;
        std::uint32_t bumped = h1.esc_count + 1;
        std::memcpy(bad.data() + 4, &bumped, 4);
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "esc_count mismatch refused");
    }
    {
        auto bad = w1;
        bad[mxfp4_pal2_bitmap_offset(kBlocks)] ^= 0x80u;
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "bitmap popcount mismatch refused");
    }
    {
        auto bad = w1;
        bad[12] |= 2u; // unknown flag bit
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "unknown flag refused");
    }
    {
        auto bad = w1;
        bad[13] = 1u; // nonzero reserved byte
        expect(!mxfp4_pal2_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "reserved byte refused");
    }
    std::printf("codec & invariants PASS\n");
}

std::vector<std::uint8_t> encode_checked_pal1(const std::vector<std::uint8_t>& raw, const char* label,
                                              bool force_raw_scales = false) {
    std::vector<std::uint8_t> wire(mxfp4_pal1_max_bytes(kRawBytes) + 64, 0);
    const std::uint32_t stored =
        mxfp4_pal1_encode(raw.data(), kRawBytes, wire.data(), force_raw_scales);
    expect(stored != 0, label);
    const auto hdr = mxfp4_pal1_header(wire.data(), stored, kRawBytes);
    expect(hdr.has_value(), label);
    if (hdr) {
        expect(hdr->magic == kMxfp4Pal1Magic, "PAL1 magic == 0x31544C50");
        expect(mxfp4_pal1_blocks_from_stored(*hdr, stored) == kBlocks, "PAL1 blocks recovered");
        const std::uint32_t nib_off =
            mxfp4_pal1_nibble_offset(kBlocks, hdr->b1_bits, hdr->esc_count, hdr->flags);
        expect((nib_off % 16u) == 0u, "PAL1 nibbles 16B aligned");
    }
    std::vector<std::uint8_t> back(kRawBytes);
    expect(mxfp4_pal1_decode(wire.data(), stored, back.data(), kRawBytes), "PAL1 decode ok");
    expect(std::memcmp(back.data(), raw.data(), kRawBytes) == 0, "PAL1 roundtrip memcmp == 0");
    wire.resize(stored);
    return wire;
}

void test_pal1_codec_and_invariants() {
    auto b0 = make_blob(101, 0);
    auto w0 = encode_checked_pal1(b0, "PAL1 4-scale");
    Mxfp4Pal1Header h0{};
    std::memcpy(&h0, w0.data(), sizeof(h0));
    expect((h0.flags & kMxfp4Pal1FlagRaw) == 0 && h0.blocks == kBlocks, "PAL1 normal header");

    // Only 2 scales -> esc_count == 0
    std::vector<std::uint8_t> b2sc(kRawBytes);
    Rng rng{999};
    for (std::uint32_t b = 0; b < kBlocks; ++b) {
        std::uint8_t* p = b2sc.data() + std::size_t(b) * kMxfp4Pal2BlockBytes;
        p[0] = (b % 5 == 0) ? 121 : 120;
        for (int j = 1; j <= 16; ++j) { p[j] = std::uint8_t(rng.next() & 0xFFu); }
    }
    auto w2sc = encode_checked_pal1(b2sc, "PAL1 2-scale 0-esc");
    Mxfp4Pal1Header h2sc{};
    std::memcpy(&h2sc, w2sc.data(), sizeof(h2sc));
    expect(h2sc.esc_count == 0 && h2sc.b1_bits == (kBlocks + 4) / 5, "PAL1 2-scale counts");
    expect(w2sc.size() < 1600000u, "PAL1 2-scale compact size");

    // 1 scale -> b1_bits == 0, esc_count == 0
    auto bz0 = make_blob(104, 3);
    auto bz1 = make_blob(105, 4);
    auto bzm = make_blob(106, 5);
    auto wz0 = encode_checked_pal1(bz0, "PAL1 all +0.0");
    auto wz1 = encode_checked_pal1(bz1, "PAL1 all -0.0");
    auto wzm = encode_checked_pal1(bzm, "PAL1 mixed +0.0/-0.0");
    Mxfp4Pal1Header hz0{};
    std::memcpy(&hz0, wz0.data(), sizeof(hz0));
    expect(hz0.b1_bits == 0 && hz0.esc_count == 0, "PAL1 1-scale zero b1/esc");
    expect(std::memcmp(wz0.data() + mxfp4_pal1_nibble_offset(kBlocks, 0, 0, 0),
                       bz0.data() + 1, 16) == 0, "PAL1 +0.0 nibbles verbatim");
    expect(std::memcmp(wz1.data() + mxfp4_pal1_nibble_offset(kBlocks, 0, 0, 0),
                       bz1.data() + 1, 16) == 0, "PAL1 -0.0 nibbles verbatim");
    (void)wzm;

    // 20,001 escapes
    auto b1 = make_blob(102, 1, 20001);
    auto w1 = encode_checked_pal1(b1, "PAL1 20001 escapes");
    Mxfp4Pal1Header h1{};
    std::memcpy(&h1, w1.data(), sizeof(h1));
    expect((h1.flags & kMxfp4Pal1FlagRaw) == 0, "PAL1 20K esc normal mode");

    // High-entropy raw-scale fallback (natural + forced)
    auto b2 = make_blob(103, 2);
    auto w2 = encode_checked_pal1(b2, "PAL1 raw-scale fallback");
    Mxfp4Pal1Header h2{};
    std::memcpy(&h2, w2.data(), sizeof(h2));
    expect((h2.flags & kMxfp4Pal1FlagRaw) != 0 && h2.b1_bits == 0 && h2.esc_count == 0,
           "PAL1 raw fallback header");
    (void)encode_checked_pal1(b2sc, "PAL1 forced raw", true);

    // Corruption refusals
    std::vector<std::uint8_t> back(kRawBytes);
    {
        auto bad = w1;
        bad[0] ^= 1;
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 bad magic refused");
    }
    {
        auto bad = w1;
        std::uint32_t bad_blk = kBlocks - 8;
        std::memcpy(bad.data() + 4, &bad_blk, 4);
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 blocks mismatch refused");
    }
    {
        auto bad = w1;
        std::uint32_t too_big = kBlocks + 1;
        std::memcpy(bad.data() + 8, &too_big, 4);
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 b1_bits > blocks refused");
    }
    {
        auto bad = w1;
        std::uint32_t too_big = h1.b1_bits + 1;
        std::memcpy(bad.data() + 12, &too_big, 4);
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 esc_count > b1_bits refused");
    }
    {
        auto bad = w1;
        bad[mxfp4_pal1_b0_offset(kBlocks)] ^= 0x80u;
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 B0 popcount mismatch refused");
    }
    {
        auto bad = w1;
        bad[mxfp4_pal1_b1_offset(kBlocks)] ^= 0x01u;
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 B1 popcount mismatch refused");
    }
    {
        auto bad = w1;
        std::uint32_t bad_pref = 1;
        std::memcpy(bad.data() + mxfp4_pal1_prefix_offset(), &bad_pref, 4);
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 corrupt prefix[0].r1_base refused");
    }
    {
        auto bad = w1;
        bad[mxfp4_pal1_prefix_offset() + 12] ^= 1u;
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 corrupt prefix[1].r2_base refused");
    }
    {
        auto bad = w1;
        bad[18] |= 2u; // unknown flag bit
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 unknown flag refused");
    }
    {
        auto bad = w1;
        bad[19] = 1u; // nonzero reserved byte
        expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
               "PAL1 reserved byte refused");
    }
    {
        // Nonzero padding byte between esc and 16B-aligned nibbles (find a blob with pad > 0)
        auto bp = make_blob(107, 1, 5);
        auto wp = encode_checked_pal1(bp, "PAL1 pad check");
        Mxfp4Pal1Header hp{};
        std::memcpy(&hp, wp.data(), sizeof(hp));
        const std::uint32_t esc_end = mxfp4_pal1_escape_offset(kBlocks, hp.b1_bits) + hp.esc_count;
        const std::uint32_t nib_off = mxfp4_pal1_nibble_offset(kBlocks, hp.b1_bits, hp.esc_count, hp.flags);
        if (nib_off > esc_end) {
            auto bad = wp;
            bad[esc_end] = 0xAAu;
            expect(!mxfp4_pal1_decode(bad.data(), std::uint32_t(bad.size()), back.data(), kRawBytes),
                   "PAL1 nonzero pad byte refused");
        }
    }
    std::printf("PAL1-2level codec & invariants PASS\n");
}

void test_cpu_parity(const std::vector<std::uint8_t>& raw, const std::vector<std::uint8_t>& pal2,
                     const char* label) {
    Rng rng{12345};
    auto rand_vec = [&](int n) {
        std::vector<float> v(static_cast<std::size_t>(n));
        for (float& f : v) {
            const float x = (float(int(rng.next() % 2001) - 1000) / 500.0f);
            // Round inputs to BF16 like the runtime does.
            const auto u = std::bit_cast<std::uint32_t>(x);
            f = std::bit_cast<float>((u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U);
        }
        return v;
    };
    for (int up : {1, 0}) {
        const int k = up ? m5::Nano::latent : m5::Nano::width;
        const int n = up ? m5::Nano::width : m5::Nano::latent;
        const int begin = up ? 33 : 17;
        const int end   = up ? 97 : 81;
        std::vector<std::vector<float>> xs;
        for (int c = 0; c < 4; ++c) { xs.push_back(rand_vec(k)); }
        for (int cols : {1, 2, 3, 4}) {
            for (bool act : {false, true}) {
                std::vector<std::vector<float>> out_raw_avx(cols, std::vector<float>(n, 0.f));
                std::vector<std::vector<float>> out_pal_avx(cols, std::vector<float>(n, 0.f));
                std::vector<std::vector<float>> out_pal_sca(cols, std::vector<float>(n, 0.f));
                m5::CpuRowsCall call{};
                call.k        = k;
                call.begin    = begin;
                call.end      = end;
                call.columns  = cols;
                call.activate = act;
                for (int c = 0; c < cols; ++c) { call.x[c] = xs[c].data(); }

                call.weights = raw.data();
                call.pal2_bytes = 0;
                for (int c = 0; c < cols; ++c) { call.out[c] = out_raw_avx[c].data(); }
                m5::cpu_rows_avx2(call);

                call.weights = pal2.data();
                call.pal2_bytes = std::uint32_t(pal2.size());
                for (int c = 0; c < cols; ++c) { call.out[c] = out_pal_avx[c].data(); }
                m5::cpu_rows_avx2(call);

                for (int c = 0; c < cols; ++c) { call.out[c] = out_pal_sca[c].data(); }
                m5::cpu_rows_scalar(call);

                for (int c = 0; c < cols; ++c) {
                    const std::size_t off = std::size_t(begin);
                    const std::size_t len = std::size_t(end - begin) * sizeof(float);
                    if (std::memcmp(out_raw_avx[c].data() + off, out_pal_avx[c].data() + off, len) != 0) {
                        std::printf("FAIL: CPU AVX2 %s up=%d cols=%d act=%d\n", label, up, cols, int(act));
                        ++failures;
                    }
                    if (std::memcmp(out_raw_avx[c].data() + off, out_pal_sca[c].data() + off, len) != 0) {
                        std::printf("FAIL: CPU scalar %s up=%d cols=%d act=%d\n", label, up, cols, int(act));
                        ++failures;
                    }
                }
            }
        }
    }
}

std::vector<std::vector<std::uint8_t>> load_real_blobs() {
    std::vector<std::vector<std::uint8_t>> out;
    const char* dir = std::getenv("NINFER_PAL2_BLOB_DIR");
    if (!dir) { return out; }
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with("blob-") && name.ends_with(".bin")) { paths.push_back(entry.path()); }
    }
    std::sort(paths.begin(), paths.end());
    std::uint64_t sum_raw = 0, sum_pal2 = 0;
    std::size_t fallbacks = 0;
    for (const auto& path : paths) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(in.tellg()));
        if (raw.size() != kRawBytes) { continue; }
        in.seekg(0);
        in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        auto w = encode_checked(raw, path.filename().c_str());
        Mxfp4Pal2Header hdr{};
        std::memcpy(&hdr, w.data(), sizeof(hdr));
        if (hdr.flags & kMxfp4Pal2FlagRaw) { ++fallbacks; }
        sum_raw += raw.size();
        sum_pal2 += w.size();
        std::printf("real %s: %zu -> %zu B (R=%.6f, esc=%u, raw_fb=%u)\n",
                    path.filename().c_str(), raw.size(), w.size(),
                    double(w.size()) / double(raw.size()), hdr.esc_count,
                    hdr.flags & kMxfp4Pal2FlagRaw);
        out.push_back(std::move(raw));
    }
    if (sum_raw) {
        std::printf("real aggregate (%zu blobs): R=%.6f, raw_fallbacks=%zu\n",
                    out.size(), double(sum_pal2) / double(sum_raw), fallbacks);
    }
    return out;
}

int test_gpu_parity(const std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>>& cases) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    CUDA_CHECK(cudaSetDevice(0));
    constexpr int kExperts = 8;
    expect(int(cases.size()) >= kExperts, "need >= 8 GPU test cases");
    const std::size_t slot_pad = kRawBytes + 512;

    std::vector<DeviceBuffer> raw_bufs, pal_bufs;
    std::vector<const void*> raw_ptrs(6 * kExperts, nullptr), pal_ptrs(6 * kExperts, nullptr);
    for (int e = 0; e < kExperts; ++e) {
        const auto& [raw, pal] = cases[std::size_t(e)];
        raw_bufs.emplace_back(slot_pad);
        pal_bufs.emplace_back(slot_pad);
        CUDA_CHECK(cudaMemset(raw_bufs.back().p, 0, slot_pad));
        CUDA_CHECK(cudaMemset(pal_bufs.back().p, 0, slot_pad));
        CUDA_CHECK(cudaMemcpy(raw_bufs.back().p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pal_bufs.back().p, pal.data(), pal.size(), cudaMemcpyHostToDevice));
        // For even experts, test PAL2 in mixed mask; odd experts test PAL2 in all-PAL2 mask.
        raw_ptrs[e]                = raw_bufs.back().p;
        raw_ptrs[3 * kExperts + e] = raw_bufs.back().p;
        pal_ptrs[e]                = pal_bufs.back().p;
        pal_ptrs[3 * kExperts + e] = pal_bufs.back().p;
    }
    // Mixed table: even experts PAL2, odd experts raw.
    std::vector<const void*> mix_ptrs = pal_ptrs;
    std::uint32_t all_mask[2] = {(1u << kExperts) - 1u, (1u << kExperts) - 1u};
    std::uint32_t mix_mask[2] = {0x55u, 0x55u};
    for (int e = 1; e < kExperts; e += 2) {
        mix_ptrs[e]                = raw_ptrs[e];
        mix_ptrs[3 * kExperts + e] = raw_ptrs[3 * kExperts + e];
    }

    DeviceBuffer d_raw_tbl(raw_ptrs.size() * sizeof(void*));
    DeviceBuffer d_pal_tbl(pal_ptrs.size() * sizeof(void*));
    DeviceBuffer d_mix_tbl(mix_ptrs.size() * sizeof(void*));
    DeviceBuffer d_all_mask(sizeof(all_mask)), d_mix_mask(sizeof(mix_mask));
    CUDA_CHECK(cudaMemcpy(d_raw_tbl.p, raw_ptrs.data(), raw_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pal_tbl.p, pal_ptrs.data(), pal_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mix_tbl.p, mix_ptrs.data(), mix_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_all_mask.p, all_mask, sizeof(all_mask), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mix_mask.p, mix_mask, sizeof(mix_mask), cudaMemcpyHostToDevice));

    m5::Layer layer{};
    Rng rng{777};
    auto check_call = [&](int n, bool sparse, bool grouped, bool mixed) {
        const int pairs = n * m5::selected;
        std::vector<int> ids(static_cast<std::size_t>(pairs));
        for (int p = 0; p < pairs; ++p) {
            ids[std::size_t(p)] = (p % 3 == 0 && p > 0) ? ids[std::size_t(p - 1)] : int(rng.next() % kExperts);
        }
        std::vector<__nv_bfloat16> h_in(static_cast<std::size_t>(n) * m5::Nano::latent);
        for (auto& v : h_in) { v = __float2bfloat16_rn(float(int(rng.next() % 1001) - 500) / 250.0f); }

        DeviceBuffer d_ids(ids.size() * sizeof(int));
        DeviceBuffer d_in(h_in.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_mid_r(std::size_t(pairs) * m5::Nano::width * sizeof(__nv_bfloat16));
        DeviceBuffer d_mid_p(std::size_t(pairs) * m5::Nano::width * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_r(std::size_t(pairs) * m5::Nano::latent * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_p(std::size_t(pairs) * m5::Nano::latent * sizeof(__nv_bfloat16));
        DeviceBuffer d_ws(m5::kernels::expert_workspace_bytes(n) + 256);
        CUDA_CHECK(cudaMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), h_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_mid_r.p, 0, d_mid_r.bytes));
        CUDA_CHECK(cudaMemset(d_mid_p.p, 0, d_mid_p.bytes));
        CUDA_CHECK(cudaMemset(d_out_r.p, 0, d_out_r.bytes));
        CUDA_CHECK(cudaMemset(d_out_p.p, 0, d_out_p.bytes));

        const auto* tbl_p  = static_cast<const void* const*>(mixed ? d_mix_tbl.p : d_pal_tbl.p);
        const auto* mask_p = static_cast<const std::uint32_t*>(mixed ? d_mix_mask.p : d_all_mask.p);
        if (grouped) {
            m5::kernels::grouped_experts(layer, static_cast<const void* const*>(d_raw_tbl.p),
                                         kExperts, static_cast<const int*>(d_ids.p),
                                         static_cast<const m5::kernels::B*>(d_in.p),
                                         static_cast<m5::kernels::B*>(d_mid_r.p),
                                         static_cast<m5::kernels::B*>(d_out_r.p), d_ws.p, n, nullptr);
            m5::kernels::grouped_experts(layer, tbl_p, kExperts, static_cast<const int*>(d_ids.p),
                                         static_cast<const m5::kernels::B*>(d_in.p),
                                         static_cast<m5::kernels::B*>(d_mid_p.p),
                                         static_cast<m5::kernels::B*>(d_out_p.p), d_ws.p, n, nullptr,
                                         mask_p);
        } else {
            m5::kernels::narrow_experts(layer, static_cast<const void* const*>(d_raw_tbl.p),
                                        kExperts, static_cast<const int*>(d_ids.p),
                                        static_cast<const m5::kernels::B*>(d_in.p),
                                        static_cast<m5::kernels::B*>(d_mid_r.p),
                                        static_cast<m5::kernels::B*>(d_out_r.p), n, nullptr, sparse);
            m5::kernels::narrow_experts(layer, tbl_p, kExperts, static_cast<const int*>(d_ids.p),
                                        static_cast<const m5::kernels::B*>(d_in.p),
                                        static_cast<m5::kernels::B*>(d_mid_p.p),
                                        static_cast<m5::kernels::B*>(d_out_p.p), n, nullptr, sparse,
                                        mask_p);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<std::uint8_t> mr(d_mid_r.bytes), mp(d_mid_p.bytes), or_(d_out_r.bytes), op(d_out_p.bytes);
        CUDA_CHECK(cudaMemcpy(mr.data(), d_mid_r.p, mr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mp.data(), d_mid_p.p, mp.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(or_.data(), d_out_r.p, or_.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(op.data(), d_out_p.p, op.size(), cudaMemcpyDeviceToHost));
        if (mr != mp) {
            std::printf("FAIL: GPU mid mismatch n=%d sparse=%d grouped=%d mixed=%d\n",
                        n, int(sparse), int(grouped), int(mixed));
            ++failures;
        }
        if (or_ != op) {
            std::printf("FAIL: GPU out mismatch n=%d sparse=%d grouped=%d mixed=%d\n",
                        n, int(sparse), int(grouped), int(mixed));
            ++failures;
        }
    };

    check_call(1, false, false, false);
    check_call(1, true, false, false);
    check_call(1, false, false, true);
    check_call(4, false, false, false);
    check_call(4, false, false, true);
    check_call(20, false, true, false);
    check_call(20, false, true, true);
    std::printf("GPU narrow + grouped parity PASS\n");
    return 0;
}

} // namespace

int main() {
    test_codec_and_invariants();
    test_pal1_codec_and_invariants();
    auto reals = load_real_blobs();
    std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>> cases;
    cases.emplace_back(make_blob(11, 0), encode_checked(make_blob(11, 0), "0 esc"));
    cases.emplace_back(make_blob(12, 1, 1), encode_checked(make_blob(12, 1, 1), "align 1"));
    cases.emplace_back(make_blob(13, 1, 2), encode_checked(make_blob(13, 1, 2), "align 2"));
    cases.emplace_back(make_blob(14, 1, 3), encode_checked(make_blob(14, 1, 3), "align 3"));
    cases.emplace_back(make_blob(15, 1, 20001), encode_checked(make_blob(15, 1, 20001), "20K esc"));
    cases.emplace_back(make_blob(16, 2), encode_checked(make_blob(16, 2), "raw fallback"));
    cases.emplace_back(make_blob(17, 5), encode_checked(make_blob(17, 5), "signed zeros"));
    cases.emplace_back(make_blob(18, 1, 0), encode_checked(make_blob(18, 1, 0), "forced raw", true));
    for (const auto& r : reals) {
        cases.emplace_back(r, encode_checked(r, "real"));
    }
    for (std::size_t i = 0; i < cases.size(); ++i) {
        test_cpu_parity(cases[i].first, cases[i].second, i < 8 ? "pal2-synth" : "pal2-real");
    }

    // PAL1-2level CPU + GPU parity cases (incl. real blobs & mixed PAL1/PAL2/raw).
    std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>> pal1_cases;
    pal1_cases.emplace_back(make_blob(21, 0), encode_checked_pal1(make_blob(21, 0), "PAL1 0 esc"));
    pal1_cases.emplace_back(make_blob(22, 1, 1), encode_checked_pal1(make_blob(22, 1, 1), "PAL1 1 esc"));
    pal1_cases.emplace_back(make_blob(23, 1, 7), encode_checked_pal1(make_blob(23, 1, 7), "PAL1 7 esc"));
    pal1_cases.emplace_back(make_blob(24, 1, 513), encode_checked_pal1(make_blob(24, 1, 513), "PAL1 513 esc"));
    pal1_cases.emplace_back(make_blob(25, 1, 20001), encode_checked_pal1(make_blob(25, 1, 20001), "PAL1 20K esc"));
    pal1_cases.emplace_back(make_blob(26, 2), encode_checked_pal1(make_blob(26, 2), "PAL1 raw fallback"));
    pal1_cases.emplace_back(make_blob(27, 5), encode_checked_pal1(make_blob(27, 5), "PAL1 signed zeros"));
    pal1_cases.emplace_back(make_blob(28, 3), encode_checked_pal1(make_blob(28, 3), "PAL1 forced raw", true));
    for (const auto& r : reals) {
        pal1_cases.emplace_back(r, encode_checked_pal1(r, "PAL1 real"));
    }
    for (std::size_t i = 0; i < pal1_cases.size(); ++i) {
        test_cpu_parity(pal1_cases[i].first, pal1_cases[i].second, i < 8 ? "pal1-synth" : "pal1-real");
    }
    if (!reals.empty()) {
        // Ensure real blobs occupy GPU mixed-test slots too.
        for (std::size_t i = 0; i < std::min<std::size_t>(reals.size(), 8); ++i) {
            if (i != 5 && i != 7) {
                cases[i]      = cases[8 + i];
                pal1_cases[i] = pal1_cases[8 + i];
            }
        }
    }
    const int gpu_rc1 = test_gpu_parity(cases);
    const int gpu_rc2 = test_gpu_parity(pal1_cases);
    // Mixed PAL1 + PAL2 + raw in the same table
    std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>> hybrid_cases;
    for (std::size_t i = 0; i < 8; ++i) {
        hybrid_cases.push_back((i & 1) ? cases[i] : pal1_cases[i]);
    }
    const int gpu_rc3 = test_gpu_parity(hybrid_cases);
    if (failures != 0) { return 1; }
    if (gpu_rc1 == 77 || gpu_rc2 == 77 || gpu_rc3 == 77) { return 77; }
    std::printf("ninfer_pal2_test (PAL2 + PAL1-2level) ALL PASS\n");
    return 0;
}

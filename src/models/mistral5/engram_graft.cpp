// Engram graft sidecar for Mistral 5 Nano: manifest, donor tokenizer, hash bridge, table reads,
// staging and the cuBLAS projection. Ported from basalt PR #3932 (Orolol, MIT)
// `src/models/mistral5/engram_graft.cpp` and `engram_graft_spec.cpp`; see engram_graft.h for the
// adaptation notes.

#include "models/mistral5/engram_graft.h"

#include "core/device_launch.h"
#include "core/graph_branch.h"

#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::mistral5 {
namespace {

using Json = nlohmann::json;
namespace fs = std::filesystem;

constexpr int hidden = Nano::hidden;

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { throw std::runtime_error("engram graft: cannot open " + path.string()); }
    const auto size = f.tellg();
    if (size < 0) { throw std::runtime_error("engram graft: cannot size " + path.string()); }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    f.seekg(0, std::ios::beg);
    if (size > 0 && !f.read(reinterpret_cast<char*>(out.data()), size)) {
        throw std::runtime_error("engram graft: cannot read " + path.string());
    }
    return out;
}

std::string resolve_rel(const fs::path& base, const std::string& p) {
    if (p.empty()) { return {}; }
    const fs::path fp(p);
    return fp.is_absolute() ? p : (base / fp).lexically_normal().string();
}

std::string first_existing(const fs::path& dir, std::initializer_list<const char*> names) {
    std::error_code ec;
    for (const char* n : names) {
        const fs::path c = dir / n;
        if (fs::exists(c, ec)) { return c.string(); }
    }
    return {};
}

// IEEE-754 E4M3FN code to float, and a UE8M0 exponent byte to its power of two.
const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const float sign = (b & 0x80) ? -1.0F : 1.0F;
            const int exp    = (b >> 3) & 0x0F;
            const int man    = b & 0x07;
            float value      = 0.0F;
            if (exp == 0) {
                value = (static_cast<float>(man) / 8.0F) * std::ldexp(1.0F, -6);
            } else if (exp == 15 && man == 7) {
                value = 0.0F; // the NaN encoding reads as zero, as the donor's table does
            } else {
                value = (1.0F + static_cast<float>(man) / 8.0F) * std::ldexp(1.0F, exp - 7);
            }
            t[static_cast<std::size_t>(b)] = sign * value;
        }
        return t;
    }();
    return table;
}

float e8m0_to_float(std::uint8_t u) {
    if (u == 0 || u == 255) { return 0.0F; }
    return std::ldexp(1.0F, static_cast<int>(u) - 127);
}

// A window assembled from recipient token pieces may begin or end inside a UTF-8 code point
// when its first or current token is a byte fragment. Basalt's bridge_token_rows treats any
// unencodable window as dead and moves on; validate here so only invalid UTF-8 is handled locally
// and genuine donor-tokenizer failures still propagate.
bool valid_utf8(std::string_view text) {
    const auto continuation = [&](std::size_t i) {
        return i < text.size() && (static_cast<unsigned char>(text[i]) & 0xC0U) == 0x80U;
    };
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80U) {
            ++i;
            continue;
        }
        if (c >= 0xC2U && c <= 0xDFU) {
            if (!continuation(i + 1)) { return false; }
            i += 2;
            continue;
        }
        if (c >= 0xE0U && c <= 0xEFU) {
            if (i + 2 >= text.size() || !continuation(i + 2)) { return false; }
            const auto c1 = static_cast<unsigned char>(text[i + 1]);
            if ((c == 0xE0U && (c1 < 0xA0U || c1 > 0xBFU)) ||
                (c == 0xEDU && (c1 < 0x80U || c1 > 0x9FU)) ||
                (c != 0xE0U && c != 0xEDU && (c1 & 0xC0U) != 0x80U)) {
                return false;
            }
            i += 3;
            continue;
        }
        if (c >= 0xF0U && c <= 0xF4U) {
            if (i + 3 >= text.size() || !continuation(i + 2) || !continuation(i + 3)) {
                return false;
            }
            const auto c1 = static_cast<unsigned char>(text[i + 1]);
            if ((c == 0xF0U && (c1 < 0x90U || c1 > 0xBFU)) ||
                (c == 0xF4U && (c1 < 0x80U || c1 > 0x8FU)) ||
                (c != 0xF0U && c != 0xF4U && (c1 & 0xC0U) != 0x80U)) {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

std::uint16_t float_to_half(float value) { return engram_float_to_half(value); }

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000U) << 16;
    const int exp            = (h >> 10) & 0x1F;
    const std::uint32_t man  = h & 0x3FFU;
    std::uint32_t bits       = sign;
    if (exp == 31) {
        bits |= 0x7F800000U | (man << 13);
    } else if (exp == 0) {
        if (man == 0) { bits = sign; }
        else {
            int e = -14;
            std::uint32_t m = man;
            while ((m & 0x400U) == 0) { m <<= 1; --e; }
            m &= 0x3FFU;
            bits = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
        }
    } else {
        bits = sign | (std::uint32_t(exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint64_t now_ns() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}

} // namespace

std::uint16_t engram_float_to_half(float value) {
    std::uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x & 0x80000000U) >> 16;
    int exponent             = static_cast<int>((x >> 23) & 0xffU) - 127 + 15;
    std::uint32_t mantissa   = x & 0x7fffffU;
    if (exponent >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00U); }
    if (exponent <= 0) {
        if (exponent < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        const std::uint32_t add   = ((1U << (shift - 1)) - 1U) + ((mantissa >> shift) & 1U);
        return static_cast<std::uint16_t>(sign | ((mantissa + add) >> shift));
    }
    const std::uint32_t add = 0xfffU + ((mantissa >> 13) & 1U);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10) |
                                      ((mantissa + add) >> 13));
}

std::int32_t engram_shuffle_in_bucket(std::int32_t row_id, std::uint32_t offset, std::uint32_t prime,
                                      std::uint64_t seed, int slot, int col) {
    if (prime <= 1U) { return row_id; }
    const std::uint64_t r = static_cast<std::uint64_t>(static_cast<std::uint32_t>(row_id) - offset);
    std::uint64_t x = r + 0x9E3779B97F4A7C15ULL *
                              (seed * 64ULL + static_cast<std::uint64_t>(static_cast<std::uint32_t>(slot)) * 24ULL +
                               static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) + 1ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return static_cast<std::int32_t>(offset + static_cast<std::uint32_t>(x % static_cast<std::uint64_t>(prime)));
}

void engram_hash_donor_ids(const EngramGraftMeta& meta, int slot, const std::int32_t* ds_ids, int n_ds,
                           EngramGraftMode mode, std::uint64_t shuffle_seed, std::int32_t* out_rows) {
    const int n_gram = meta.n_gram;
    const int n_cols = meta.n_cols();
    const std::uint64_t* mult   = meta.mult.data() + static_cast<std::size_t>(slot) * n_gram;
    const std::uint32_t* offs   = meta.offsets.data() + static_cast<std::size_t>(slot) * n_cols;
    const std::uint32_t* primes = meta.primes.data() + static_cast<std::size_t>(slot) * n_cols;
    const std::int32_t pad      = meta.pad_mapped_id;
    const auto cid              = [&](std::int32_t id) -> std::int32_t {
        if (id < 0 || static_cast<std::size_t>(id) >= meta.token_map.size()) { return -1; }
        return meta.token_map[static_cast<std::size_t>(id)];
    };

    std::vector<std::uint64_t> toks(static_cast<std::size_t>(n_gram), 0);
    const std::int32_t c0 = n_ds > 0 ? cid(ds_ids[n_ds - 1]) : -1;
    bool blocked           = c0 < 0;
    toks[0]                = static_cast<std::uint64_t>(blocked ? pad : c0);
    for (int s = 1; s < n_gram; ++s) {
        const int idx         = n_ds - 1 - s;
        const std::int32_t c  = idx < 0 ? -1 : cid(ds_ids[idx]);
        blocked               = blocked || (c < 0);
        toks[static_cast<std::size_t>(s)] = static_cast<std::uint64_t>(blocked ? pad : c);
    }

    std::uint64_t rolling = toks[0] * mult[0];
    for (int o = 1; o < n_gram; ++o) {
        rolling ^= toks[static_cast<std::size_t>(o)] * mult[o];
        for (int h = 0; h < meta.heads_per_ngram; ++h) {
            const int col        = (o - 1) * meta.heads_per_ngram + h;
            const std::uint32_t pr = primes[col];
            std::int32_t rid = static_cast<std::int32_t>(
                (pr ? static_cast<std::uint32_t>(rolling % static_cast<std::uint64_t>(pr)) : 0U) + offs[col]);
            if (mode == EngramGraftMode::ShuffledHash) {
                rid = engram_shuffle_in_bucket(rid, offs[col], pr, shuffle_seed, slot, col);
            }
            out_rows[col] = rid;
        }
    }
}

EngramGraft::EngramGraft(const fs::path& path, const Model& model, std::uint32_t sequences,
                         cublasHandle_t blas)
    : blas_(blas) {
    if (!model.frontend.tokenizer) {
        throw std::runtime_error("engram graft: the model carries no tokenizer");
    }
    recipient_ = model.frontend.tokenizer;
    history_.assign(std::max<std::uint32_t>(sequences, 1), {});
    load_spec(path);
    load_meta();
    load_donor_tokenizer();
    load_table();
    load_weights();
    const std::size_t row_dim = static_cast<std::size_t>(meta_.row_dim());
    host_rows_ = std::make_unique<PinnedHostBuffer>(kEngramTile * row_dim * sizeof(std::uint16_t));
    host_keep_ = std::make_unique<PinnedHostBuffer>(kEngramTile * sizeof(float));
    host_bytes_ += kEngramTile * (row_dim * sizeof(std::uint16_t) + sizeof(float));
    dev_rows_ = DeviceBuffer(kEngramTile * row_dim * sizeof(std::uint16_t));
    dev_keep_ = DeviceBuffer(kEngramTile * sizeof(float));
    dev_kv_   = DeviceBuffer(kEngramTile * (kEngramStreams + 1) * hidden * sizeof(float));
    dev_gates_ = DeviceBuffer(kEngramTile * sizeof(float));
    host_gates_.assign(kEngramTile, 0.0F);
    dev_h_ = DeviceBuffer(kEngramTile * static_cast<std::size_t>(hidden) * sizeof(float));
    dev_h_post_ = DeviceBuffer(kEngramTile * static_cast<std::size_t>(hidden) * sizeof(float));
    host_h_.assign(kEngramTile * static_cast<std::size_t>(hidden), 0.0F);
    host_h_post_.assign(kEngramTile * static_cast<std::size_t>(hidden), 0.0F);
    device_bytes_ += dev_rows_.bytes + dev_keep_.bytes + dev_kv_.bytes + dev_gates_.bytes +
                     dev_h_.bytes + dev_h_post_.bytes;
    // --- CUDA-graph staging + bounded VRAM row cache (fixed addresses, allocated once) ---
    CUDA_CHECK(cudaGetDevice(&device_index_));
    {
        const int n_cols  = meta_.n_cols();
        const int max_ids = kEngramTile * n_cols; // 6144 table-row requests per tile at most
        dev_suffix_       = DeviceBuffer(kEngramTile * 4 * sizeof(std::int32_t));
        dev_row_ids_      = DeviceBuffer(max_ids * sizeof(std::int32_t));
        dev_token_map_    = DeviceBuffer(meta_.token_map.size() * sizeof(std::int32_t));
        dev_token_map_.copy_from_host(meta_.token_map.data(), dev_token_map_.bytes);
        dev_mult_   = DeviceBuffer(meta_.mult.size() * sizeof(std::uint64_t));
        dev_mult_.copy_from_host(meta_.mult.data(), dev_mult_.bytes);
        dev_primes_ = DeviceBuffer(meta_.primes.size() * sizeof(std::uint32_t));
        dev_primes_.copy_from_host(meta_.primes.data(), dev_primes_.bytes);
        dev_offsets_ = DeviceBuffer(meta_.offsets.size() * sizeof(std::uint32_t));
        dev_offsets_.copy_from_host(meta_.offsets.data(), dev_offsets_.bytes);
        std::array<float, 256> lut{};
        const auto& table = e4m3_table();
        for (int i = 0; i < 256; ++i) { lut[std::size_t(i)] = table[std::size_t(i)]; }
        dev_lut_ = DeviceBuffer(lut.size() * sizeof(float));
        dev_lut_.copy_from_host(lut.data(), dev_lut_.bytes);
        dev_miss_count_ = DeviceBuffer(sizeof(std::uint32_t));
        dev_miss_list_  = DeviceBuffer(2 * max_ids * sizeof(std::int32_t));
        dev_miss_ids_   = DeviceBuffer(max_ids * sizeof(std::int32_t));
        dev_codes_stage_  = DeviceBuffer(max_ids * std::size_t(meta_.head_dim));
        dev_scales_stage_ = DeviceBuffer(max_ids * std::size_t(meta_.head_dim / 32));
        // Bounded VRAM row cache: exact donor row bytes (256 FP8 codes + 8 UE8M0 scales),
        // direct-mapped by engram_cache_slot. Budget cap 512 MiB; default ~320 MiB here so
        // the 3090 keeps headroom beside the elastic expert cache (peak 23.6 GiB measured).
        cache_slots_ = spec_.cache_slots ? std::uint32_t(spec_.cache_slots) : 640000U;
        cache_data_  = DeviceBuffer(std::size_t(cache_slots_) * 264);
        cache_tags_  = DeviceBuffer(std::size_t(cache_slots_) * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemset(cache_tags_.p, 0xFF, cache_tags_.bytes));
        host_cache_tags_.assign(cache_slots_, -1);
        cache_bytes_ = cache_data_.bytes + cache_tags_.bytes;
        host_suffix_      = std::make_unique<PinnedHostBuffer>(kEngramTile * 4 * sizeof(std::int32_t));
        host_row_ids_     = std::make_unique<PinnedHostBuffer>(max_ids * sizeof(std::int32_t));
        host_codes_stage_ = std::make_unique<PinnedHostBuffer>(max_ids * std::size_t(meta_.head_dim));
        host_scales_stage_ =
            std::make_unique<PinnedHostBuffer>(max_ids * std::size_t(meta_.head_dim / 32));
        host_miss_count_ = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t));
        host_gates_pinned_ = std::make_unique<PinnedHostBuffer>(kEngramTile * sizeof(float));
        host_bytes_ += host_suffix_->size() + host_row_ids_->size() + host_codes_stage_->size() +
                       host_scales_stage_->size() + host_miss_count_->size() +
                       host_gates_pinned_->size();
        device_bytes_ += dev_suffix_.bytes + dev_row_ids_.bytes + dev_token_map_.bytes +
                         dev_mult_.bytes + dev_primes_.bytes + dev_offsets_.bytes + dev_lut_.bytes +
                         dev_miss_count_.bytes + dev_miss_list_.bytes + dev_miss_ids_.bytes +
                         dev_codes_stage_.bytes + dev_scales_stage_.bytes + cache_bytes_;
        CUDA_CHECK(cudaStreamCreateWithFlags(&graft_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&prep_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&main_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&gates_done_, cudaEventDisableTiming));
        prep_disabled_ = std::getenv("NINFER_ENGRAM_NO_PREP_THREAD") != nullptr;
        if (!prep_disabled_) { prep_thread_ = std::thread(&EngramGraft::prep_thread_main, this); }
        std::fprintf(stderr,
                     "Mistral 5: Engram graft CUDA path, VRAM row cache %u slots (%.1f MiB), "
                     "prep thread %s\n",
                     cache_slots_, double(cache_bytes_) / 1048576.0,
                     prep_disabled_ ? "off" : "on");
    }
    if (const char* path = std::getenv("NINFER_ENGRAM_TRACE"); path && *path) {
        trace_.open(path, std::ios::out | std::ios::trunc);
        trace_ << "# sequence position keep gate row_sum row_ids[24]\n";
    }
    if (const char* path = std::getenv("NINFER_ENGRAM_TRACE_H"); path && *path) {
        trace_h_.open(path, std::ios::out | std::ios::binary | std::ios::trunc);
    }
}

EngramGraft::~EngramGraft() {
    if (prep_thread_.joinable()) {
        {
            std::lock_guard lock(prep_mu_);
            prep_stop_ = true;
        }
        prep_cv_.notify_all();
        prep_thread_.join();
    }
    if (graft_stream_) { (void)cudaStreamSynchronize(graft_stream_); }
    if (gates_pending_) {
        if (gates_done_) { (void)cudaEventSynchronize(gates_done_); }
        const auto* gates = static_cast<const float*>(host_gates_pinned_->data());
        for (int i = 0; i < gates_pending_rows_; ++i) {
            if (gates[std::size_t(i)] > 0.0F) { ++gate_fires_; }
        }
        gates_pending_ = false;
    }
    const auto st = stats();
    const std::uint64_t req = st.cache_hits + st.cache_misses;
    std::fprintf(stderr,
                 "Mistral 5: Engram graft stats, bridge %.1f us/call (%llu calls), hash %.1f "
                 "us/call, fetch %.1f us/call (%llu rows, %llu calls), gather %.1f us/call, cache hit %.2f%% "
                 "(%llu/%llu), evictions %llu, direct %llu, recoveries %llu, graph prepares %llu, "
                 "eager prepares %llu, gate fires %llu, dead %llu\n",
                 st.bridge_calls ? double(st.bridge_ns) / 1000.0 / double(st.bridge_calls) : 0.0,
                 (unsigned long long)st.bridge_calls,
                 st.hash_calls ? double(st.hash_ns) / 1000.0 / double(st.hash_calls) : 0.0,
                 st.fetch_calls ? double(st.fetch_ns) / 1000.0 / double(st.fetch_calls) : 0.0,
                 (unsigned long long)st.fetch_rows, (unsigned long long)st.fetch_calls,
                 st.gather_calls ? double(st.gather_ns) / 1000.0 / double(st.gather_calls) : 0.0,
                 req ? 100.0 * double(st.cache_hits) / double(req) : 0.0,
                 (unsigned long long)st.cache_hits, (unsigned long long)req,
                 (unsigned long long)st.cache_evictions, (unsigned long long)st.direct_rows,
                 (unsigned long long)st.gather_recoveries, (unsigned long long)st.graph_prepares,
                 (unsigned long long)st.eager_prepares, (unsigned long long)gate_fires_,
                 (unsigned long long)dead_rows_);
    if (prep_done_) { (void)cudaEventDestroy(prep_done_); }
    if (main_done_) { (void)cudaEventDestroy(main_done_); }
    if (gates_done_) { (void)cudaEventDestroy(gates_done_); }
    if (graft_stream_) { (void)cudaStreamDestroy(graft_stream_); }
}

EngramGraftStats EngramGraft::stats() const {
    EngramGraftStats out;
    out.bridge_ns        = c_bridge_ns_.load(std::memory_order_relaxed);
    out.bridge_calls     = c_bridge_calls_.load(std::memory_order_relaxed);
    out.hash_ns          = c_hash_ns_.load(std::memory_order_relaxed);
    out.hash_calls       = c_hash_calls_.load(std::memory_order_relaxed);
    out.fetch_ns         = c_fetch_ns_.load(std::memory_order_relaxed);
    out.fetch_rows       = c_fetch_rows_.load(std::memory_order_relaxed);
    out.fetch_calls      = c_fetch_calls_.load(std::memory_order_relaxed);
    out.gather_ns        = c_gather_ns_.load(std::memory_order_relaxed);
    out.gather_calls     = c_gather_calls_.load(std::memory_order_relaxed);
    out.cache_hits       = c_cache_hits_.load(std::memory_order_relaxed);
    out.cache_misses     = c_cache_misses_.load(std::memory_order_relaxed);
    out.cache_evictions  = c_cache_evictions_.load(std::memory_order_relaxed);
    out.direct_rows      = c_direct_rows_.load(std::memory_order_relaxed);
    out.gather_recoveries = c_recoveries_.load(std::memory_order_relaxed);
    out.graph_prepares   = c_graph_prepares_.load(std::memory_order_relaxed);
    out.eager_prepares   = c_eager_prepares_.load(std::memory_order_relaxed);
    out.prep_thread_posts = c_prep_posts_.load(std::memory_order_relaxed);
    out.rows_requested   = c_rows_requested_.load(std::memory_order_relaxed);
    return out;
}

std::uint64_t EngramGraft::rows_fetched() const noexcept { return rows_fetched_; }
std::uint64_t EngramGraft::gate_fires() const noexcept { return gate_fires_; }
std::uint64_t EngramGraft::dead_rows() const noexcept { return dead_rows_; }

int EngramGraft::slot_for_layer(int layer) const noexcept {
    for (int e = 0; e < meta_.n_slots && e < kEngramMaxSlots; ++e) {
        if (meta_.ple_layers[e] == layer && slot_[e].loaded) { return e; }
    }
    return -1;
}

void EngramGraft::load_spec(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error("--engram-graft: path does not exist: " + path.string());
    }
    fs::path manifest, base;
    if (fs::is_directory(path, ec)) {
        base = path;
        if (fs::exists(path / "engram_graft.json", ec)) { manifest = path / "engram_graft.json"; }
    } else {
        manifest = path;
        base     = path.parent_path();
    }
    spec_ = EngramGraftSpec{};
    if (!manifest.empty()) {
        const auto raw = read_file(manifest);
        const Json j   = Json::parse(raw.begin(), raw.end());
        const auto str = [&](const char* k) -> std::string {
            const auto it = j.find(k);
            return (it != j.end() && it->is_string()) ? it->get<std::string>() : std::string{};
        };
        spec_.engram_file = resolve_rel(base, str("engram_file"));
        spec_.donor_vocab = resolve_rel(base, str("donor_vocab"));
        spec_.meta_json   = resolve_rel(base, str("meta_json"));
        spec_.token_map   = resolve_rel(base, str("token_map"));
        spec_.kv_bin[0]   = resolve_rel(base, str("kv_bin").empty() ? str("kv_bin_0") : str("kv_bin"));
        spec_.gate_bin[0] = resolve_rel(base, str("gate_bin").empty() ? str("gate_bin_0") : str("gate_bin"));
        spec_.kv_bin[1]   = resolve_rel(base, str("kv_bin_1"));
        spec_.gate_bin[1] = resolve_rel(base, str("gate_bin_1"));
        if (const auto it = j.find("alpha"); it != j.end() && it->is_array()) {
            for (std::size_t i = 0; i < std::min<std::size_t>(it->size(), kEngramMaxSlots); ++i) {
                spec_.alpha[i] = it->at(i).get<float>();
            }
        }
        if (const auto it = j.find("tau"); it != j.end() && it->is_array()) {
            for (std::size_t i = 0; i < std::min<std::size_t>(it->size(), kEngramMaxSlots); ++i) {
                spec_.tau[i] = it->at(i).get<float>();
            }
        }
        if (const auto it = j.find("stream_mask"); it != j.end() && it->is_array() &&
                                                       it->size() == static_cast<std::size_t>(kEngramStreams)) {
            for (int c = 0; c < kEngramStreams; ++c) {
                spec_.stream_mask[c] = it->at(static_cast<std::size_t>(c)).get<float>();
            }
        }
        if (const auto it = j.find("window_tokens"); it != j.end() && it->is_number()) {
            spec_.window_tokens = std::max(1, it->get<int>());
        }
        if (const auto it = j.find("prefill_only"); it != j.end() && it->is_boolean()) {
            spec_.prefill_only = it->get<bool>();
        }
        if (const std::string m = str("mode"); !m.empty()) {
            if (m == "true" || m == "true_hash") {
                spec_.mode = EngramGraftMode::TrueHash;
            } else if (m == "shuffled" || m == "shuffled_hash") {
                spec_.mode = EngramGraftMode::ShuffledHash;
            } else {
                throw std::runtime_error(manifest.string() + ": unknown mode '" + m + "'");
            }
        }
        if (const auto it = j.find("shuffle_seed"); it != j.end() && it->is_number()) {
            spec_.shuffle_seed = it->get<std::uint64_t>();
        }
        if (const auto it = j.find("cache_rows"); it != j.end() && it->is_number()) {
            spec_.cache_rows = it->get<std::uint64_t>();
        }
        if (const auto it = j.find("ram_mib"); it != j.end() && it->is_number()) {
            spec_.ram_mib = it->get<std::uint64_t>();
        }
        if (const auto it = j.find("cache_slots"); it != j.end() && it->is_number()) {
            spec_.cache_slots = it->get<std::uint64_t>();
        }
    }
    if (spec_.meta_json.empty()) {
        spec_.meta_json = first_existing(base, {"ds41_engram_meta.json", "engram_meta.json"});
    }
    if (spec_.token_map.empty()) {
        spec_.token_map = first_existing(base, {"ds41_token_map.bin", "token_map.bin"});
    }
    if (spec_.kv_bin[0].empty()) {
        spec_.kv_bin[0] = first_existing(base, {"adapter_m4mx_slot0_kv_f16.bin", "slot0_kv_f16.bin"});
    }
    if (spec_.gate_bin[0].empty()) {
        spec_.gate_bin[0] = first_existing(base, {"adapter_m4mx_slot0_gate_f32.bin", "slot0_gate_f32.bin"});
    }
    if (spec_.engram_file.empty() || spec_.donor_vocab.empty() || spec_.meta_json.empty() ||
        spec_.token_map.empty()) {
        throw std::runtime_error(
            "--engram-graft: requires engram_file, donor_vocab, meta_json and token_map");
    }
    if (spec_.kv_bin[0].empty() && spec_.kv_bin[1].empty()) {
        throw std::runtime_error("--engram-graft: requires at least one adapter kv_bin/gate_bin pair");
    }
}

void EngramGraft::load_meta() {
    const auto raw = read_file(spec_.meta_json);
    const Json j   = Json::parse(raw.begin(), raw.end());
    const auto num = [&](const char* k, std::int64_t def) -> std::int64_t {
        const auto it = j.find(k);
        return (it != j.end() && it->is_number()) ? it->get<std::int64_t>() : def;
    };
    meta_                  = EngramGraftMeta{};
    meta_.n_gram           = static_cast<int>(num("ngram_size", 4));
    meta_.heads_per_ngram  = static_cast<int>(num("heads_per_ngram", 8));
    meta_.head_dim         = static_cast<int>(num("ple_head_dim", num("engram_ne0", 256)));
    meta_.n_rows           = static_cast<std::uint64_t>(num("engram_ne1", 0));
    meta_.pad_mapped_id    = static_cast<std::int32_t>(num("engram_pad_mapped_id", num("engram_pad_token_id", 2)));
    if (const auto it = j.find("ple_layers"); it != j.end() && it->is_array() && !it->empty()) {
        meta_.n_slots = static_cast<int>(std::min<std::size_t>(it->size(), kEngramMaxSlots));
        for (int s = 0; s < meta_.n_slots; ++s) {
            meta_.ple_layers[s] = it->at(static_cast<std::size_t>(s)).get<int>();
        }
    } else {
        meta_.n_slots       = 1;
        meta_.ple_layers[0] = 1;
    }
    const int n_cols = meta_.n_cols();
    if (meta_.n_gram < 2 || meta_.heads_per_ngram <= 0 || meta_.head_dim <= 0 ||
        meta_.row_dim() % 64 != 0 || meta_.head_dim % 32 != 0) {
        throw std::runtime_error(spec_.meta_json.string() + ": unsupported Engram geometry");
    }
    const auto mult = j.find("layer_multipliers_u64");
    const auto offs = j.find("head_offsets");
    const auto prs  = j.find("head_vocab_sizes");
    if (mult == j.end() || !mult->is_array() ||
        static_cast<int>(mult->size()) < meta_.n_slots * meta_.n_gram || offs == j.end() ||
        !offs->is_array() || static_cast<int>(offs->size()) < meta_.n_slots * n_cols ||
        prs == j.end() || !prs->is_array() || static_cast<int>(prs->size()) < meta_.n_slots * n_cols) {
        throw std::runtime_error(spec_.meta_json.string() +
                                 ": missing layer_multipliers_u64, head_offsets or head_vocab_sizes");
    }
    meta_.mult.resize(static_cast<std::size_t>(meta_.n_slots * meta_.n_gram));
    for (std::size_t i = 0; i < meta_.mult.size(); ++i) { meta_.mult[i] = mult->at(i).get<std::uint64_t>(); }
    meta_.offsets.resize(static_cast<std::size_t>(meta_.n_slots * n_cols));
    meta_.primes.resize(static_cast<std::size_t>(meta_.n_slots * n_cols));
    for (std::size_t i = 0; i < meta_.offsets.size(); ++i) {
        meta_.offsets[i] = offs->at(i).get<std::uint32_t>();
        meta_.primes[i]  = prs->at(i).get<std::uint32_t>();
    }
    const auto tmap       = read_file(spec_.token_map);
    const std::int64_t n  = num("token_map_size", 0);
    if (n > 0 && tmap.size() == static_cast<std::size_t>(n) * 8) {
        meta_.token_map.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < meta_.token_map.size(); ++i) {
            std::int64_t v = 0;
            std::memcpy(&v, tmap.data() + i * 8, 8);
            meta_.token_map[i] = static_cast<std::int32_t>(v);
        }
    } else if ((n <= 0 && tmap.size() % 4 == 0) ||
               (n > 0 && tmap.size() == static_cast<std::size_t>(n) * 4)) {
        meta_.token_map.resize(tmap.size() / 4);
        std::memcpy(meta_.token_map.data(), tmap.data(), tmap.size());
    } else {
        throw std::runtime_error(spec_.token_map.string() + ": unexpected token map byte size");
    }
}

void EngramGraft::load_donor_tokenizer() {
    fs::path json = spec_.donor_vocab;
    std::error_code ec;
    if (fs::is_directory(json, ec)) {
        json = json / "tokenizer.json";
        if (!fs::exists(json, ec)) { json = json.parent_path() / "tokenizer.json"; }
    }
    if (!fs::exists(json, ec)) {
        throw std::runtime_error("--engram-graft: no donor tokenizer.json at " + spec_.donor_vocab.string());
    }
    const auto bytes = read_file(json);
    donor_json_.assign(bytes.begin(), bytes.end());
    const fs::path config = json.parent_path() / "tokenizer_config.json";
    if (fs::exists(config, ec)) {
        const auto c = read_file(config);
        donor_config_.assign(c.begin(), c.end());
    }
    const fs::path generation = json.parent_path() / "generation_config.json";
    if (fs::exists(generation, ec)) {
        const auto g = read_file(generation);
        donor_generation_.assign(g.begin(), g.end());
    } else {
        donor_generation_ = "{}"; // the tokenizer requires all three resources to be present
    }
    donor_ = std::make_unique<qwen3_5::frontend::Tokenizer>(
        qwen3_5::frontend::TokenizerResources{donor_json_, donor_config_, donor_generation_});
}

void EngramGraft::load_table() {
    // The official DeepSeek-V4.1-Flash-1214 shard stores the Layer-1 table as two tensors: FP8
    // E4M3FN codes [rows, 256] and UE8M0 block scales [rows, 8]. One NgramTableReader serves each.
    std::ifstream f(spec_.engram_file, std::ios::binary);
    if (!f) { throw std::runtime_error("engram graft: cannot open " + spec_.engram_file.string()); }
    std::uint64_t header_bytes = 0;
    f.read(reinterpret_cast<char*>(&header_bytes), sizeof(header_bytes));
    if (!f || header_bytes == 0 || header_bytes > (64ULL << 20)) {
        throw std::runtime_error(spec_.engram_file.string() + ": not a safetensors file");
    }
    std::string header(static_cast<std::size_t>(header_bytes), '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_bytes));
    if (!f) { throw std::runtime_error(spec_.engram_file.string() + ": truncated safetensors header"); }
    const Json h = Json::parse(header);
    const std::uint64_t base = 8 + header_bytes;

    std::string weight_key, scale_key;
    for (const auto& [key, value] : h.items()) {
        if (key == "__metadata__") { continue; }
        const bool layer1 = key.find("layers.1.") != std::string::npos;
        if (key.ends_with("engram.embed.weight") && (weight_key.empty() || layer1)) { weight_key = key; }
        if ((key.ends_with("engram.embed.scale") || key.ends_with("engram.embed.weight_scale_inv")) &&
            (scale_key.empty() || layer1)) {
            scale_key = key;
        }
    }
    if (weight_key.empty() || scale_key.empty()) {
        throw std::runtime_error(spec_.engram_file.string() +
                                 ": no layers.1.engram.embed.weight/.scale tensor in the shard");
    }
    const auto& w = h.at(weight_key);
    const auto& s = h.at(scale_key);
    const std::uint64_t rows = w.at("shape").at(0).get<std::uint64_t>();
    const std::uint64_t width = w.at("shape").at(1).get<std::uint64_t>();
    const std::uint64_t scales = s.at("shape").at(1).get<std::uint64_t>();
    if (width != static_cast<std::uint64_t>(meta_.head_dim) ||
        scales != width / 32 || rows != meta_.n_rows) {
        throw std::runtime_error(spec_.engram_file.string() + ": table geometry " + std::to_string(rows) +
                                 "x" + std::to_string(width) + "+" + std::to_string(scales) +
                                 " differs from the manifest's " + std::to_string(meta_.n_rows) + "x" +
                                 std::to_string(meta_.head_dim));
    }
    weight_offset_ = base + w.at("data_offsets").at(0).get<std::uint64_t>();
    scale_offset_  = base + s.at("data_offsets").at(0).get<std::uint64_t>();

    qwen4_exp::NgramReadOptions options;
    options.residency    = NgramResidency::Disk;
    options.io           = NgramIo::Buffered;
    options.budget_bytes = spec_.ram_mib << 20;
    options.depth        = 64;
    options.dedupe       = true;

    qwen4_exp::NgramTableLayout weights_layout;
    weights_layout.row_bytes = static_cast<std::uint32_t>(width);
    weights_layout.rows      = rows;
    weights_layout.segments.push_back({spec_.engram_file, weight_offset_, rows * width});
    qwen4_exp::NgramTableLayout scales_layout;
    scales_layout.row_bytes = static_cast<std::uint32_t>(scales);
    scales_layout.rows      = rows;
    scales_layout.segments.push_back({spec_.engram_file, scale_offset_, rows * scales});
    weights_ = std::make_unique<qwen4_exp::NgramTableReader>(weights_layout, options);
    scales_  = std::make_unique<qwen4_exp::NgramTableReader>(scales_layout, options);
    table_fd_ = ::open(spec_.engram_file.string().c_str(), O_RDONLY | O_CLOEXEC);
    if (table_fd_ < 0) {
        throw std::runtime_error("engram graft: cannot open table for direct reads");
    }
}

void EngramGraft::load_weights() {
    const std::size_t row_dim = static_cast<std::size_t>(meta_.row_dim());
    const std::size_t kv_rows = static_cast<std::size_t>(kEngramStreams + 1) * hidden;
    for (int e = 0; e < meta_.n_slots && e < kEngramMaxSlots; ++e) {
        if (spec_.kv_bin[e].empty() || spec_.gate_bin[e].empty()) { continue; }
        const auto kv   = read_file(spec_.kv_bin[e]);
        const auto gate = read_file(spec_.gate_bin[e]);
        if (kv.size() != kv_rows * row_dim * sizeof(std::uint16_t)) {
            throw std::runtime_error(spec_.kv_bin[e].string() + ": expected " +
                                     std::to_string(kv_rows * row_dim * 2) + " bytes, got " +
                                     std::to_string(kv.size()));
        }
        if (gate.size() != static_cast<std::size_t>(kEngramStreams) * hidden * sizeof(float)) {
            throw std::runtime_error(spec_.gate_bin[e].string() + ": unexpected gate size");
        }
        slot_[e].kv   = DeviceBuffer(kv.size());
        slot_[e].gate = DeviceBuffer(gate.size());
        slot_[e].kv.copy_from_host(kv.data(), kv.size());
        slot_[e].gate.copy_from_host(gate.data(), gate.size());
        slot_[e].alpha  = spec_.alpha[e];
        slot_[e].tau    = spec_.tau[e];
        slot_[e].loaded = true;
        device_bytes_ += slot_[e].kv.bytes + slot_[e].gate.bytes;
    }
    int loaded = 0;
    for (const auto& s : slot_) { loaded += s.loaded ? 1 : 0; }
    if (loaded == 0) { throw std::runtime_error("--engram-graft: no adapter slot was loaded"); }
}

std::int32_t EngramGraft::token_at(std::uint32_t sequence, std::int64_t position,
                                   std::span<const std::int32_t> call_tokens, std::int64_t pos0) const {
    if (position >= pos0) {
        const std::int64_t i = position - pos0;
        return i < static_cast<std::int64_t>(call_tokens.size()) ? call_tokens[static_cast<std::size_t>(i)] : -1;
    }
    const auto& history = history_[std::min<std::size_t>(sequence, history_.size() - 1)];
    return (position >= 0 && static_cast<std::size_t>(position) < history.size())
               ? history[static_cast<std::size_t>(position)]
               : -1;
}

bool EngramGraft::bridge(std::uint32_t sequence, std::int64_t position,
                         std::span<const std::int32_t> call_tokens, std::int64_t pos0,
                         std::vector<std::int32_t>& donor_ids) const {
    donor_ids.clear();
    const auto valid = [&](std::int32_t t) {
        return t >= 0 && static_cast<std::size_t>(t) < recipient_->vocab_size() &&
               !recipient_->is_special_token(t);
    };
    if (!valid(token_at(sequence, position, call_tokens, pos0))) { return false; }
    std::string bytes;
    const int window = std::max(1, spec_.window_tokens);
    int count        = 0;
    for (std::int64_t q = position; q >= 0 && count < window; --q) {
        const std::int32_t t = token_at(sequence, q, call_tokens, pos0);
        if (!valid(t)) { break; }
        const auto piece = recipient_->decoded_token(t);
        bytes.insert(0, piece.bytes);
        ++count;
    }
    if (bytes.empty()) { return false; }
    // Incomplete UTF-8 at either window boundary makes this position dead; the bytes stay in
    // the recipient token history so the next token can complete the character.
    if (!valid_utf8(bytes)) { return false; }
    qwen3_5::frontend::EncodeOptions options;
    options.parse_added_tokens = false;
    const auto ids              = donor_->encode(bytes, options);
    donor_ids.assign(ids.begin(), ids.end());
    return !donor_ids.empty();
}

void EngramGraft::observe(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::uint32_t position) {
    auto& history = history_[std::min<std::size_t>(sequence, history_.size() - 1)];
    if (history.size() > position) { history.resize(position); }
    history.insert(history.end(), tokens.begin(), tokens.end());
}

void EngramGraft::reset(std::uint32_t sequence) noexcept {
    if (sequence < history_.size()) { history_[sequence].clear(); }
}

void EngramGraft::begin_call(std::span<const std::int32_t> tokens, std::span<const EngramSeg> segs) {
    call_tokens_ = tokens;
    call_segs_.assign(segs.begin(), segs.end());
    call_open_       = true;
    graph_prepared_  = false;
}

void EngramGraft::end_call() noexcept {
    if (gates_pending_ && gates_done_ && cudaEventQuery(gates_done_) == cudaSuccess) {
        const auto* gates = static_cast<const float*>(host_gates_pinned_->data());
        for (int i = 0; i < gates_pending_rows_; ++i) {
            if (gates[std::size_t(i)] > 0.0F) { ++gate_fires_; }
        }
        gates_pending_ = false;
    }
    if (trace_.is_open()) { trace_.flush(); }
    if (trace_h_.is_open()) { trace_h_.flush(); }
    call_open_   = false;
    call_tokens_ = {};
    call_segs_.clear();
}

bool EngramGraft::bridge_rows(std::uint32_t sequence, std::int64_t position,
                              std::span<const std::int32_t> call_tokens, std::int64_t pos0, int slot,
                              std::int32_t* out_rows, bool& dead) const {
    std::vector<std::int32_t> donor_ids;
    dead = !bridge(sequence, position, call_tokens, pos0, donor_ids);
    if (dead) { return true; }
    engram_hash_donor_ids(meta_, slot, donor_ids.data(), static_cast<int>(donor_ids.size()), spec_.mode,
                          spec_.shuffle_seed, out_rows);
    return true;
}

bool EngramGraft::fetch_row(int slot, std::int64_t position, std::span<const std::int32_t> call_tokens,
                            std::int64_t pos0, float* out_row, bool& dead) {
    const int n_cols = meta_.n_cols();
    row_ids_scratch_.assign(static_cast<std::size_t>(n_cols), -1);
    if (!bridge_rows(0, position, call_tokens, pos0, slot, row_ids_scratch_.data(), dead)) { return false; }
    if (dead) {
        std::fill(out_row, out_row + meta_.row_dim(), 0.0F);
        return true;
    }
    ids_scratch_.assign(row_ids_scratch_.begin(), row_ids_scratch_.end());
    raw_weights_.resize(ids_scratch_.size() * static_cast<std::size_t>(meta_.head_dim));
    raw_scales_.resize(ids_scratch_.size() * static_cast<std::size_t>(meta_.head_dim / 32));
    weights_->read_rows(ids_scratch_, raw_weights_);
    scales_->read_rows(ids_scratch_, raw_scales_);
    const auto& lut = e4m3_table();
    for (int c = 0; c < n_cols; ++c) {
        const std::uint8_t* w = raw_weights_.data() + static_cast<std::size_t>(c) * meta_.head_dim;
        const std::uint8_t* s = raw_scales_.data() + static_cast<std::size_t>(c) * (meta_.head_dim / 32);
        float* out            = out_row + static_cast<std::size_t>(c) * meta_.head_dim;
        for (int blk = 0; blk < meta_.head_dim / 32; ++blk) {
            const float scale = e8m0_to_float(s[blk]);
            for (int j = 0; j < 32; ++j) {
                out[blk * 32 + j] = lut[w[blk * 32 + j]] * scale;
            }
        }
    }
    rows_fetched_ += ids_scratch_.size();
    return true;
}


bool EngramGraft::read_table_raw(int row_id, std::uint8_t* codes, std::uint8_t* scales) {
    if (row_id < 0 || std::uint64_t(row_id) >= meta_.n_rows) { return false; }
    const std::array<std::uint64_t, 1> ids{std::uint64_t(row_id)};
    weights_->read_rows(ids, std::span<std::uint8_t>(codes, std::size_t(meta_.head_dim)));
    scales_->read_rows(ids, std::span<std::uint8_t>(scales, std::size_t(meta_.head_dim / 32)));
    return true;
}

bool EngramGraft::read_table_row(int row_id, float* out_row) {
    std::array<std::uint8_t, 256> codes{};
    std::array<std::uint8_t, 8> scales{};
    if (!read_table_raw(row_id, codes.data(), scales.data())) { return false; }
    const auto& lut = e4m3_table();
    for (int blk = 0; blk < meta_.head_dim / 32; ++blk) {
        const float scale = e8m0_to_float(scales[std::size_t(blk)]);
        for (int j = 0; j < 32; ++j) {
            out_row[blk * 32 + j] = lut[codes[std::size_t(blk * 32 + j)]] * scale;
        }
    }
    return true;
}

bool EngramGraft::read_table_row_direct(std::int32_t row_id, float* out_row) {
    return read_table_row(row_id, out_row);
}

bool EngramGraft::read_table_row_cached(std::int32_t row_id, std::uint16_t* out_row_bits) {
    if (row_id < 0 || std::uint64_t(row_id) >= meta_.n_rows) { return false; }
    const std::uint32_t slot = engram_cache_slot(row_id, cache_slots_);
    if (host_cache_tags_[slot] != row_id) {
        std::array<std::uint8_t, 256> codes{};
        std::array<std::uint8_t, 8> scales{};
        if (!read_table_raw(row_id, codes.data(), scales.data())) { return false; }
        std::memcpy(host_codes_stage_->data(), codes.data(), codes.size());
        std::memcpy(host_scales_stage_->data(), scales.data(), scales.size());
        const std::int32_t id = row_id;
        CUDA_CHECK(cudaMemcpyAsync(dev_codes_stage_.p, host_codes_stage_->data(), codes.size(),
                                   cudaMemcpyHostToDevice, graft_stream_));
        CUDA_CHECK(cudaMemcpyAsync(dev_scales_stage_.p, host_scales_stage_->data(), scales.size(),
                                   cudaMemcpyHostToDevice, graft_stream_));
        CUDA_CHECK(cudaMemcpyAsync(dev_miss_ids_.p, &id, sizeof(id), cudaMemcpyHostToDevice,
                                   graft_stream_));
        engram_fill_gpu(static_cast<const std::uint8_t*>(dev_codes_stage_.p),
                        static_cast<const std::uint8_t*>(dev_scales_stage_.p),
                        static_cast<const std::int32_t*>(dev_miss_ids_.p), 1, meta_.head_dim,
                        static_cast<std::uint8_t*>(cache_data_.p),
                        static_cast<std::int32_t*>(cache_tags_.p), cache_slots_, graft_stream_);
        if (host_cache_tags_[slot] >= 0 && host_cache_tags_[slot] != row_id) {
            c_cache_evictions_.fetch_add(1, std::memory_order_relaxed);
        }
        host_cache_tags_[slot] = row_id;
        c_cache_misses_.fetch_add(1, std::memory_order_relaxed);
        c_fetch_rows_.fetch_add(1, std::memory_order_relaxed);
    } else {
        c_cache_hits_.fetch_add(1, std::memory_order_relaxed);
    }
    // dev_rows_ row 0 doubles as the 256-wide output scratch (tests run sequentially).
    engram_cache_row_gpu(static_cast<const std::uint8_t*>(cache_data_.p),
                         static_cast<const std::int32_t*>(cache_tags_.p), cache_slots_, row_id,
                         static_cast<const float*>(dev_lut_.p), meta_.head_dim,
                         static_cast<std::uint16_t*>(dev_rows_.p),
                         static_cast<std::uint32_t*>(dev_miss_count_.p), graft_stream_);
    std::array<std::uint16_t, 256> bits{};
    std::uint32_t missed = 1;
    CUDA_CHECK(cudaMemcpyAsync(bits.data(), dev_rows_.p, bits.size() * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, graft_stream_));
    CUDA_CHECK(cudaMemcpyAsync(&missed, dev_miss_count_.p, sizeof(missed), cudaMemcpyDeviceToHost,
                               graft_stream_));
    CUDA_CHECK(cudaStreamSynchronize(graft_stream_));
    if (missed) { return false; }
    std::memcpy(out_row_bits, bits.data(), bits.size() * sizeof(std::uint16_t));
    return true;
}

std::vector<EngramGraft::RowPrep> EngramGraft::bridge_tile(int t0, int tn) {
    const auto started = now_ns();
    std::vector<RowPrep> out;
    out.resize(std::size_t(tn));
    std::vector<std::int32_t> donor_ids;
    for (int local = 0; local < tn; ++local) {
        const int r = t0 + local;
        const EngramSeg* seg = nullptr;
        for (const auto& candidate : call_segs_) {
            if (r >= candidate.row0 && r < candidate.row0 + candidate.rows) {
                seg = &candidate;
                break;
            }
        }
        if (!seg) { continue; }
        RowPrep& prep            = out[std::size_t(local)];
        const int in_segment     = r - seg->row0;
        prep.position            = seg->pos0 + in_segment;
        prep.sequence            = seg->sequence;
        const auto segment_tokens = call_tokens_.subspan(
            std::size_t(seg->tok_offset), std::size_t(seg->rows));
        donor_ids.clear();
        if (!bridge(seg->sequence, prep.position, segment_tokens, seg->pos0, donor_ids)) {
            ++dead_rows_;
            continue;
        }
        prep.dead = false;
        for (int t = 0; t < 4; ++t) {
            const std::int64_t idx = std::int64_t(donor_ids.size()) - 1 - t;
            prep.suffix[std::size_t(t)] = idx >= 0 ? donor_ids[std::size_t(idx)] : -1;
        }
        if (trace_.is_open() || trace_h_.is_open()) { prep.donor_ids = donor_ids; }
    }
    c_bridge_ns_.fetch_add(now_ns() - started, std::memory_order_relaxed);
    c_bridge_calls_.fetch_add(1, std::memory_order_relaxed);
    return out;
}

void EngramGraft::stage_prepared(int slot, const std::vector<RowPrep>& preps,
                                 cudaStream_t main_stream) {
    const int tn     = int(preps.size());
    const int n_cols = meta_.n_cols();
    if (tn <= 0) { return; }
    if (main_done_recorded_) {
        CUDA_CHECK(cudaStreamWaitEvent(graft_stream_, main_done_));
    }
    // Donor suffixes + keep into the fixed buffers.
    auto* host_suffix = static_cast<std::int32_t*>(host_suffix_->data());
    auto* host_keep   = static_cast<float*>(host_keep_->data());
    for (int i = 0; i < tn; ++i) {
        const RowPrep& prep = preps[std::size_t(i)];
        for (int t = 0; t < 4; ++t) { host_suffix[i * 4 + t] = prep.suffix[std::size_t(t)]; }
        host_keep[i] = prep.dead ? 0.0F : 1.0F;
    }
    const auto hash_started = now_ns();
    CUDA_CHECK(cudaMemcpyAsync(dev_suffix_.p, host_suffix, tn * 4 * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, graft_stream_));
    CUDA_CHECK(cudaMemcpyAsync(dev_keep_.p, host_keep, tn * sizeof(float), cudaMemcpyHostToDevice,
                               graft_stream_));
    engram_hash_gpu(static_cast<const std::int32_t*>(dev_suffix_.p),
                    static_cast<const float*>(dev_keep_.p),
                    static_cast<const std::int32_t*>(dev_token_map_.p), int(meta_.token_map.size()),
                    static_cast<const std::uint64_t*>(dev_mult_.p) + slot * meta_.n_gram,
                    static_cast<const std::uint32_t*>(dev_primes_.p) + slot * n_cols,
                    static_cast<const std::uint32_t*>(dev_offsets_.p) + slot * n_cols,
                    meta_.pad_mapped_id, spec_.mode == EngramGraftMode::ShuffledHash,
                    spec_.shuffle_seed, slot, tn, static_cast<std::int32_t*>(dev_row_ids_.p),
                    graft_stream_);
    auto* host_ids = static_cast<std::int32_t*>(host_row_ids_->data());
    CUDA_CHECK(cudaMemcpyAsync(host_ids, dev_row_ids_.p, tn * n_cols * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, graft_stream_));
    CUDA_CHECK(cudaStreamSynchronize(graft_stream_));
    c_hash_ns_.fetch_add(now_ns() - hash_started, std::memory_order_relaxed);
    c_hash_calls_.fetch_add(1, std::memory_order_relaxed);

    // Cache analysis on the host mirror: distinct rows, intra-tile slot collisions go direct.
    struct Req { int local, col; std::int32_t row; };
    std::vector<Req> reqs;
    reqs.reserve(std::size_t(tn) * n_cols);
    std::vector<std::int32_t> distinct;
    for (int local = 0; local < tn; ++local) {
        if (preps[std::size_t(local)].dead) { continue; }
        for (int c = 0; c < n_cols; ++c) {
            const std::int32_t row = host_ids[local * n_cols + c];
            if (row < 0 || std::uint64_t(row) >= meta_.n_rows) { continue; }
            reqs.push_back({local, c, row});
            distinct.push_back(row);
        }
    }
    c_rows_requested_.fetch_add(reqs.size(), std::memory_order_relaxed);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::unordered_map<std::uint32_t, std::int32_t> slot_owner;
    std::vector<std::int32_t> fill_rows, direct_rows_list;
    for (const std::int32_t row : distinct) {
        const std::uint32_t at = engram_cache_slot(row, cache_slots_);
        if (host_cache_tags_[at] == row) {
            slot_owner[at] = row;
            continue;
        }
        if (slot_owner.count(at)) {
            direct_rows_list.push_back(row); // would evict a row this same tile still needs
        } else {
            slot_owner[at] = row;
            fill_rows.push_back(row);
        }
    }
    {
        std::unordered_map<std::int32_t, char> direct_set;
        for (const auto row : direct_rows_list) { direct_set[row] = 1; }
        std::uint64_t hits = 0, misses = 0;
        for (const auto& req : reqs) {
            if (!direct_set.count(req.row) && host_cache_tags_[engram_cache_slot(req.row, cache_slots_)] == req.row) {
                ++hits;
            } else {
                ++misses;
            }
        }
        c_cache_hits_.fetch_add(hits, std::memory_order_relaxed);
        c_cache_misses_.fetch_add(misses, std::memory_order_relaxed);
        c_direct_rows_.fetch_add(direct_rows_list.size(), std::memory_order_relaxed);
    }

    // Fetch fill + direct rows from the table files (the only host-file phase).
    std::vector<std::int32_t> fetch_ids = fill_rows;
    fetch_ids.insert(fetch_ids.end(), direct_rows_list.begin(), direct_rows_list.end());
    if (!fetch_ids.empty()) {
        const auto fetch_started = now_ns();
        ids_scratch_.assign(fetch_ids.begin(), fetch_ids.end());
        raw_weights_.resize(ids_scratch_.size() * std::size_t(meta_.head_dim));
        raw_scales_.resize(ids_scratch_.size() * std::size_t(meta_.head_dim / 32));
        if (fetch_ids.size() <= 4) {
            // Small decode batches: direct positioned reads. The reader's pool/dedupe path
            // costs milliseconds per small batch; page-cache preads of 264 B cost microseconds
            // and return the identical file bytes.
            const auto pread_full = [&](std::uint8_t* dst, std::size_t bytes, std::uint64_t at) {
                std::size_t done = 0;
                while (done < bytes) {
                    const ssize_t got = ::pread(table_fd_, dst + done, bytes - done,
                                                off_t(at + done));
                    if (got <= 0) {
                        throw std::runtime_error("engram graft: short table pread");
                    }
                    done += std::size_t(got);
                }
            };
            for (std::size_t i = 0; i < fetch_ids.size(); ++i) {
                const std::uint64_t row = std::uint64_t(fetch_ids[i]);
                pread_full(raw_weights_.data() + i * std::size_t(meta_.head_dim),
                           std::size_t(meta_.head_dim), weight_offset_ + row * meta_.head_dim);
                pread_full(raw_scales_.data() + i * std::size_t(meta_.head_dim / 32),
                           std::size_t(meta_.head_dim / 32),
                           scale_offset_ + row * (meta_.head_dim / 32));
            }
        } else {
            weights_->read_rows(ids_scratch_, raw_weights_);
            scales_->read_rows(ids_scratch_, raw_scales_);
        }
        rows_fetched_ += ids_scratch_.size();
        c_fetch_ns_.fetch_add(now_ns() - fetch_started, std::memory_order_relaxed);
        c_fetch_rows_.fetch_add(ids_scratch_.size(), std::memory_order_relaxed);
        c_fetch_calls_.fetch_add(1, std::memory_order_relaxed);
    }
    const auto fetch_index = [&](std::int32_t row) {
        return int(std::lower_bound(fetch_ids.begin(), fetch_ids.end(), row) - fetch_ids.begin());
    };
    // fetch_ids is fill (unsorted order kept) followed by direct; index by linear map instead.
    std::unordered_map<std::int32_t, int> fetch_pos;
    for (int i = 0; i < int(fetch_ids.size()); ++i) { fetch_pos[fetch_ids[std::size_t(i)]] = i; }
    (void)fetch_index;

    const auto gather_started = now_ns();
    if (!fill_rows.empty()) {
        auto* codes_stage  = static_cast<std::uint8_t*>(host_codes_stage_->data());
        auto* scales_stage = static_cast<std::uint8_t*>(host_scales_stage_->data());
        std::vector<std::int32_t> miss_ids(fill_rows.begin(), fill_rows.end());
        for (int i = 0; i < int(fill_rows.size()); ++i) {
            const int src = fetch_pos[fill_rows[std::size_t(i)]];
            std::memcpy(codes_stage + std::size_t(i) * meta_.head_dim,
                        raw_weights_.data() + std::size_t(src) * meta_.head_dim, meta_.head_dim);
            std::memcpy(scales_stage + std::size_t(i) * (meta_.head_dim / 32),
                        raw_scales_.data() + std::size_t(src) * (meta_.head_dim / 32),
                        meta_.head_dim / 32);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_codes_stage_.p, codes_stage,
                                   fill_rows.size() * std::size_t(meta_.head_dim),
                                   cudaMemcpyHostToDevice, graft_stream_));
        CUDA_CHECK(cudaMemcpyAsync(dev_scales_stage_.p, scales_stage,
                                   fill_rows.size() * std::size_t(meta_.head_dim / 32),
                                   cudaMemcpyHostToDevice, graft_stream_));
        CUDA_CHECK(cudaMemcpyAsync(dev_miss_ids_.p, miss_ids.data(),
                                   miss_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   graft_stream_));
        engram_fill_gpu(static_cast<const std::uint8_t*>(dev_codes_stage_.p),
                        static_cast<const std::uint8_t*>(dev_scales_stage_.p),
                        static_cast<const std::int32_t*>(dev_miss_ids_.p), int(fill_rows.size()),
                        meta_.head_dim, static_cast<std::uint8_t*>(cache_data_.p),
                        static_cast<std::int32_t*>(cache_tags_.p), cache_slots_, graft_stream_);
        for (const std::int32_t row : fill_rows) {
            const std::uint32_t at = engram_cache_slot(row, cache_slots_);
            if (host_cache_tags_[at] >= 0 && host_cache_tags_[at] != row) {
                c_cache_evictions_.fetch_add(1, std::memory_order_relaxed);
            }
            host_cache_tags_[at] = row;
        }
    }
    CUDA_CHECK(cudaMemsetAsync(dev_miss_count_.p, 0, sizeof(std::uint32_t), graft_stream_));
    engram_gather_gpu(static_cast<const std::uint8_t*>(cache_data_.p),
                      static_cast<const std::int32_t*>(cache_tags_.p), cache_slots_,
                      static_cast<const std::int32_t*>(dev_row_ids_.p),
                      static_cast<const float*>(dev_keep_.p),
                      static_cast<const float*>(dev_lut_.p), std::uint32_t(meta_.n_rows), tn, n_cols,
                      meta_.head_dim, static_cast<std::uint16_t*>(dev_rows_.p),
                      static_cast<std::uint32_t*>(dev_miss_count_.p),
                      static_cast<std::int32_t*>(dev_miss_list_.p), tn * n_cols, graft_stream_);
    // Direct rows (intra-tile slot collisions): dequantise on host exactly as the oracle and
    // overwrite their slices after the gather, still on the graft stream.
    if (!direct_rows_list.empty()) {
        const auto& lut = e4m3_table();
        auto* host_rows = static_cast<std::uint16_t*>(host_rows_->data());
        const int row_dim = meta_.row_dim();
        for (const auto& req : reqs) {
            const auto it = fetch_pos.find(req.row);
            if (it == fetch_pos.end()) { continue; }
            if (std::find(direct_rows_list.begin(), direct_rows_list.end(), req.row) ==
                direct_rows_list.end()) {
                continue;
            }
            const std::uint8_t* w = raw_weights_.data() + std::size_t(it->second) * meta_.head_dim;
            const std::uint8_t* sc = raw_scales_.data() + std::size_t(it->second) * (meta_.head_dim / 32);
            std::uint16_t* out = host_rows + std::size_t(req.local) * row_dim +
                                 std::size_t(req.col) * meta_.head_dim;
            for (int blk = 0; blk < meta_.head_dim / 32; ++blk) {
                const float scale = e8m0_to_float(sc[blk]);
                for (int j = 0; j < 32; ++j) {
                    out[blk * 32 + j] = float_to_half(lut[w[blk * 32 + j]] * scale);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::uint16_t*>(dev_rows_.p) + std::size_t(req.local) * row_dim +
                    std::size_t(req.col) * meta_.head_dim,
                out, std::size_t(meta_.head_dim) * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                graft_stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(graft_stream_));
    c_gather_ns_.fetch_add(now_ns() - gather_started, std::memory_order_relaxed);
    c_gather_calls_.fetch_add(1, std::memory_order_relaxed);

    // Gather tag-miss recovery (mirror divergence must never silently zero a live row).
    std::uint32_t miss_count = 0;
    CUDA_CHECK(cudaMemcpy(&miss_count, dev_miss_count_.p, sizeof(miss_count),
                          cudaMemcpyDeviceToHost));
    if (miss_count > 0) {
        c_recoveries_.fetch_add(1, std::memory_order_relaxed);
        const int capacity = tn * n_cols;
        std::vector<std::int32_t> miss_list(2 * std::size_t(capacity));
        CUDA_CHECK(cudaMemcpy(miss_list.data(), dev_miss_list_.p,
                              miss_list.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        auto* host_rows = static_cast<std::uint16_t*>(host_rows_->data());
        const int row_dim = meta_.row_dim();
        const std::uint32_t count = std::min<std::uint32_t>(miss_count, std::uint32_t(capacity));
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::int32_t row = miss_list[i];
            const int pair         = miss_list[std::size_t(capacity) + i];
            const int local = pair / n_cols, col = pair % n_cols;
            row_f32_.assign(std::size_t(meta_.head_dim), 0.0F);
            if (!read_table_row(row, row_f32_.data())) { continue; }
            // read_table_row writes 256 floats starting at row_f32_ base; offset per call is 0
            std::uint16_t* out = host_rows + std::size_t(local) * row_dim +
                                 std::size_t(col) * meta_.head_dim;
            for (int j = 0; j < meta_.head_dim; ++j) {
                out[j] = float_to_half(row_f32_[std::size_t(j)]);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::uint16_t*>(dev_rows_.p) + std::size_t(local) * row_dim +
                    std::size_t(col) * meta_.head_dim,
                out, std::size_t(meta_.head_dim) * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                graft_stream_));
            const std::uint32_t at = engram_cache_slot(row, cache_slots_);
            host_cache_tags_[at] = row; // heal the mirror (device tag written by recovery below)
            engram_fill_gpu(nullptr, nullptr, nullptr, 0, meta_.head_dim,
                            static_cast<std::uint8_t*>(cache_data_.p),
                            static_cast<std::int32_t*>(cache_tags_.p), cache_slots_, graft_stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(graft_stream_));
    }

    // Env-gated gather verification (diagnostics): every live slice vs a direct file read.
    static const bool verify_gather = std::getenv("NINFER_ENGRAM_VERIFY_GATHER") != nullptr;
    if (verify_gather) {
        std::vector<std::uint16_t> staged(std::size_t(tn) * meta_.row_dim());
        CUDA_CHECK(cudaMemcpy(staged.data(), dev_rows_.p,
                              staged.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (const auto& req : reqs) {
            row_f32_.assign(std::size_t(meta_.head_dim), 0.0F);
            if (!read_table_row(req.row, row_f32_.data())) { continue; }
            const std::uint16_t* slice = staged.data() + std::size_t(req.local) * meta_.row_dim() +
                                         std::size_t(req.col) * meta_.head_dim;
            for (int j = 0; j < meta_.head_dim; ++j) {
                if (slice[j] != float_to_half(row_f32_[std::size_t(j)])) {
                    if (bad < 10) {
                        const std::uint32_t at = engram_cache_slot(req.row, cache_slots_);
                        std::int32_t dev_tag = -2;
                        (void)cudaMemcpy(&dev_tag,
                                         static_cast<const std::int32_t*>(cache_tags_.p) + at,
                                         sizeof(dev_tag), cudaMemcpyDeviceToHost);
                        const bool in_fill = std::find(fill_rows.begin(), fill_rows.end(), req.row) !=
                                             fill_rows.end();
                        const bool in_direct =
                            std::find(direct_rows_list.begin(), direct_rows_list.end(), req.row) !=
                            direct_rows_list.end();
                        std::fprintf(stderr,
                                     "engram verify: BAD row %d local %d col %d slot %u mirror %d "
                                     "devtag %d fill %d direct %d j %d got %u want %u\n",
                                     req.row, req.local, req.col, at, host_cache_tags_[at], dev_tag,
                                     int(in_fill), int(in_direct), j, unsigned(slice[j]),
                                     unsigned(float_to_half(row_f32_[std::size_t(j)])));
                    }
                    ++bad;
                    break;
                }
            }
        }
        if (bad) {
            std::fprintf(stderr, "engram verify: %d bad slices in tile tn=%d\n", bad, tn);
        }
    }

    if (trace_.is_open() || trace_h_.is_open()) {
        trace_preps_ = preps;
        trace_row_ids_.assign(host_ids, host_ids + tn * n_cols);
    }
    if (main_stream) {
        CUDA_CHECK(cudaEventRecord(prep_done_, graft_stream_));
        CUDA_CHECK(cudaStreamWaitEvent(main_stream, prep_done_));
    }
}

void EngramGraft::enqueue_projection(int slot, int tn, float* residual, float rms_eps,
                                     cudaStream_t stream, bool debug_h) {
    const int row_dim = meta_.row_dim();
    const std::size_t kv_rows = std::size_t(kEngramStreams + 1) * hidden;
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSetStream(blas_, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("engram graft: cuBLAS stream refused");
    }
    const auto status = cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, int(kv_rows), tn, row_dim,
                                     &alpha, slot_[slot].kv.p, CUDA_R_16F, row_dim, dev_rows_.p,
                                     CUDA_R_16F, row_dim, &beta, dev_kv_.p, CUDA_R_32F, int(kv_rows),
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("engram graft: cuBLAS projection failed");
    }
    engram_graft_apply(static_cast<const float*>(dev_kv_.p),
                       static_cast<const float*>(slot_[slot].gate.p),
                       static_cast<const float*>(dev_keep_.p), tn, hidden, rms_eps, slot_[slot].tau,
                       slot_[slot].alpha, spec_.stream_mask[0], spec_.stream_mask[1],
                       spec_.stream_mask[2], residual, static_cast<float*>(dev_gates_.p),
                       debug_h ? static_cast<float*>(dev_h_.p) : nullptr,
                       debug_h ? static_cast<float*>(dev_h_post_.p) : nullptr, stream);
}

void EngramGraft::note_launch(cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(main_done_, stream));
    main_done_recorded_ = true;
}

void EngramGraft::prep_thread_main() {
    (void)cudaSetDevice(device_index_);
    for (;;) {
        int slot = -1;
        cudaStream_t stream = nullptr;
        {
            std::unique_lock lock(prep_mu_);
            prep_cv_.wait(lock, [&] { return prep_stop_ || prep_pending_; });
            if (prep_stop_) { return; }
            slot   = prep_slot_;
            stream = prep_stream_;
            prep_pending_ = false;
        }
        std::exception_ptr error;
        try {
            int total = 0;
            for (const auto& seg : call_segs_) { total += seg.rows; }
            if (total > 0 && total <= kEngramTile && slot >= 0) {
                auto preps = bridge_tile(0, total);
                stage_prepared(slot, preps, stream);
            }
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard lock(prep_mu_);
            prep_error_     = error;
            prep_done_flag_ = true;
        }
        prep_cv_.notify_all();
    }
}

bool EngramGraft::prepare_graph(cudaStream_t stream) {
    if (!call_open_) { return false; }
    int slot = -1;
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if (slot_[e].loaded) { slot = e; break; }
    }
    int total = 0;
    for (const auto& seg : call_segs_) { total += seg.rows; }
    if (slot < 0 || total <= 0 || total > kEngramTile) { return false; }
    if (spec_.prefill_only && total == 1) {
        // The eager oracle stages nothing for a lone row under prefill_only (keep stays 0).
        std::vector<RowPrep> preps;
        preps.resize(std::size_t(total));
        int at = 0;
        for (const auto& seg : call_segs_) {
            for (int i = 0; i < seg.rows; ++i) {
                preps[std::size_t(at)].position = seg.pos0 + i;
                preps[std::size_t(at)].sequence = seg.sequence;
                ++at;
            }
        }
        stage_prepared(slot, preps, stream);
        graph_prepared_ = true;
        c_graph_prepares_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (prep_disabled_) {
        auto preps = bridge_tile(0, total);
        stage_prepared(slot, preps, stream);
    } else {
        {
            std::lock_guard lock(prep_mu_);
            prep_slot_      = slot;
            prep_stream_    = stream;
            prep_error_     = nullptr;
            prep_done_flag_ = false;
            prep_pending_   = true;
        }
        c_prep_posts_.fetch_add(1, std::memory_order_relaxed);
        prep_cv_.notify_all();
        std::unique_lock lock(prep_mu_);
        prep_cv_.wait(lock, [&] { return prep_done_flag_; });
        if (prep_error_) { std::rethrow_exception(prep_error_); }
    }
    graph_prepared_ = true;
    c_graph_prepares_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool EngramGraft::hash_gpu_ids(int slot, std::span<const std::int32_t> donor_ids,
                               EngramGraftMode mode, std::uint64_t seed, std::int32_t* out_rows) {
    if (slot < 0 || slot >= kEngramMaxSlots) { return false; }
    std::array<std::int32_t, 4> suffix{{-1, -1, -1, -1}};
    for (int t = 0; t < 4; ++t) {
        const std::int64_t idx = std::int64_t(donor_ids.size()) - 1 - t;
        suffix[std::size_t(t)] = idx >= 0 ? donor_ids[std::size_t(idx)] : -1;
    }
    auto* host_suffix = static_cast<std::int32_t*>(host_suffix_->data());
    auto* host_keep   = static_cast<float*>(host_keep_->data());
    std::memcpy(host_suffix, suffix.data(), suffix.size() * sizeof(std::int32_t));
    host_keep[0] = 1.0F;
    const int n_cols = meta_.n_cols();
    CUDA_CHECK(cudaMemcpyAsync(dev_suffix_.p, host_suffix, suffix.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, graft_stream_));
    CUDA_CHECK(cudaMemcpyAsync(dev_keep_.p, host_keep, sizeof(float), cudaMemcpyHostToDevice,
                               graft_stream_));
    engram_hash_gpu(static_cast<const std::int32_t*>(dev_suffix_.p),
                    static_cast<const float*>(dev_keep_.p),
                    static_cast<const std::int32_t*>(dev_token_map_.p), int(meta_.token_map.size()),
                    static_cast<const std::uint64_t*>(dev_mult_.p) + slot * meta_.n_gram,
                    static_cast<const std::uint32_t*>(dev_primes_.p) + slot * n_cols,
                    static_cast<const std::uint32_t*>(dev_offsets_.p) + slot * n_cols,
                    meta_.pad_mapped_id, mode == EngramGraftMode::ShuffledHash, seed, slot, 1,
                    static_cast<std::int32_t*>(dev_row_ids_.p), graft_stream_);
    auto* host_ids = static_cast<std::int32_t*>(host_row_ids_->data());
    CUDA_CHECK(cudaMemcpyAsync(host_ids, dev_row_ids_.p, n_cols * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, graft_stream_));
    CUDA_CHECK(cudaStreamSynchronize(graft_stream_));
    std::memcpy(out_rows, host_ids, n_cols * sizeof(std::int32_t));
    return true;
}

bool EngramGraft::fetch_row_prepared(int slot, std::int64_t position,
                                     std::span<const std::int32_t> call_tokens, std::int64_t pos0,
                                     std::uint16_t* out_row_bits, bool& dead) {
    std::vector<std::int32_t> donor_ids;
    dead = !bridge(0, position, call_tokens, pos0, donor_ids);
    if (dead) {
        std::fill(out_row_bits, out_row_bits + meta_.row_dim(), std::uint16_t{0});
        return true;
    }
    RowPrep prep;
    prep.dead     = false;
    prep.position = position;
    for (int t = 0; t < 4; ++t) {
        const std::int64_t idx = std::int64_t(donor_ids.size()) - 1 - t;
        prep.suffix[std::size_t(t)] = idx >= 0 ? donor_ids[std::size_t(idx)] : -1;
    }
    stage_prepared(slot, std::vector<RowPrep>{prep}, nullptr);
    CUDA_CHECK(cudaMemcpy(out_row_bits, dev_rows_.p,
                          std::size_t(meta_.row_dim()) * sizeof(std::uint16_t),
                          cudaMemcpyDeviceToHost));
    return true;
}

void EngramGraft::apply(int slot, float* residual, int rows, float rms_eps, cudaStream_t stream) {
    if (slot < 0 || slot >= kEngramMaxSlots || !slot_[slot].loaded || rows <= 0) { return; }
    // Inside a captured graph the injection reads the fixed buffers prepare_graph staged:
    // enqueue only the projection + injection, with no host work or synchronisation.
    if (capturing(stream)) {
        enqueue_projection(slot, rows, residual, rms_eps, stream, false);
        return;
    }
    if (!call_open_) { return; }
    c_eager_prepares_.fetch_add(1, std::memory_order_relaxed);
    const bool trace = trace_.is_open() || trace_h_.is_open();
    for (int t0 = 0; t0 < rows; t0 += kEngramTile) {
        const int tn = std::min(kEngramTile, rows - t0);
        float* tile_residual = residual + std::size_t(t0) * kEngramStreams * hidden;
        if (spec_.prefill_only && rows == 1) {
            CUDA_CHECK(cudaMemsetAsync(dev_keep_.p, 0, tn * sizeof(float), stream));
            enqueue_projection(slot, tn, tile_residual, rms_eps, stream, false);
            note_launch(stream);
            continue;
        }
        auto preps = bridge_tile(t0, tn);
        stage_prepared(slot, preps, stream);
        enqueue_projection(slot, tn, tile_residual, rms_eps, stream, trace_h_.is_open());
        note_launch(stream);
        if (trace) {
            // Diagnostic path (unchanged semantics): read gates/debug back and synchronise.
            CUDA_CHECK(cudaMemcpyAsync(host_gates_.data(), dev_gates_.p, tn * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            if (trace_h_.is_open()) {
                CUDA_CHECK(cudaMemcpyAsync(host_h_.data(), dev_h_.p,
                                           tn * std::size_t(hidden) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(host_h_post_.data(), dev_h_post_.p,
                                           tn * std::size_t(hidden) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            std::vector<float> row_sums(std::size_t(tn), 0.0F);
            if (trace_.is_open()) {
                auto* staged = static_cast<std::uint16_t*>(host_rows_->data());
                CUDA_CHECK(cudaMemcpyAsync(staged, dev_rows_.p,
                                           tn * std::size_t(meta_.row_dim()) * sizeof(std::uint16_t),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int local = 0; local < tn; ++local) {
                    double sum = 0;
                    for (int j = 0; j < meta_.row_dim(); ++j) {
                        sum += half_to_float(staged[std::size_t(local) * meta_.row_dim() + j]);
                    }
                    row_sums[std::size_t(local)] = float(sum);
                }
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int local = 0; local < tn; ++local) {
                const float gate = host_gates_[std::size_t(local)];
                if (gate > 0.0F) { ++gate_fires_; }
                const RowPrep& prep = trace_preps_[std::size_t(local)];
                if (trace_h_.is_open()) {
                    const std::int64_t position = prep.position;
                    const float keep = prep.dead ? 0.0F : 1.0F;
                    trace_h_.write(reinterpret_cast<const char*>(&position), sizeof(position));
                    trace_h_.write(reinterpret_cast<const char*>(&keep), sizeof(float));
                    trace_h_.write(reinterpret_cast<const char*>(&gate), sizeof(float));
                    trace_h_.write(reinterpret_cast<const char*>(
                                       host_h_.data() + std::size_t(local) * hidden),
                                   std::streamsize(hidden) * sizeof(float));
                    trace_h_.write(reinterpret_cast<const char*>(
                                       host_h_post_.data() + std::size_t(local) * hidden),
                                   std::streamsize(hidden) * sizeof(float));
                }
                if (trace_.is_open()) {
                    trace_ << prep.sequence << ' ' << prep.position << ' '
                           << (prep.dead ? 0.0F : 1.0F) << ' ' << gate << ' '
                           << row_sums[std::size_t(local)];
                    const std::int32_t* ids =
                        trace_row_ids_.data() + std::size_t(local) * meta_.n_cols();
                    for (int c = 0; c < meta_.n_cols(); ++c) { trace_ << ' ' << ids[c]; }
                    trace_ << " | " << prep.donor_ids.size();
                    for (const std::int32_t id : prep.donor_ids) { trace_ << ' ' << id; }
                    trace_ << '\n';
                }
            }
        } else {
            // Lazy gate accounting: copy on-stream, count when the copy lands (next tile/call).
            if (gates_pending_) {
                if (cudaEventQuery(gates_done_) == cudaSuccess) {
                    const auto* gates = static_cast<const float*>(host_gates_pinned_->data());
                    for (int i = 0; i < gates_pending_rows_; ++i) {
                        if (gates[std::size_t(i)] > 0.0F) { ++gate_fires_; }
                    }
                    gates_pending_ = false;
                } else {
                    CUDA_CHECK(cudaEventSynchronize(gates_done_));
                    const auto* gates = static_cast<const float*>(host_gates_pinned_->data());
                    for (int i = 0; i < gates_pending_rows_; ++i) {
                        if (gates[std::size_t(i)] > 0.0F) { ++gate_fires_; }
                    }
                    gates_pending_ = false;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(host_gates_pinned_->data(), dev_gates_.p,
                                       tn * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(gates_done_, stream));
            gates_pending_      = true;
            gates_pending_rows_ = tn;
        }
    }
}

} // namespace ninfer::models::mistral5

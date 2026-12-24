// Engram graft sidecar for Mistral 5 Nano: manifest, donor tokenizer, hash bridge, table reads,
// staging and the cuBLAS projection. Ported from basalt PR #3932 (Orolol, MIT)
// `src/models/mistral5/engram_graft.cpp` and `engram_graft_spec.cpp`; see engram_graft.h for the
// adaptation notes.

#include "models/mistral5/engram_graft.h"

#include "core/device_launch.h"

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

std::uint16_t float_to_half(float value) {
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

} // namespace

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
    if (const char* path = std::getenv("NINFER_ENGRAM_TRACE"); path && *path) {
        trace_.open(path, std::ios::out | std::ios::trunc);
        trace_ << "# sequence position keep gate row_sum row_ids[24]\n";
    }
    if (const char* path = std::getenv("NINFER_ENGRAM_TRACE_H"); path && *path) {
        trace_h_.open(path, std::ios::out | std::ios::binary | std::ios::trunc);
    }
}

EngramGraft::~EngramGraft() = default;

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
    call_open_ = true;
}

void EngramGraft::end_call() noexcept {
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

void EngramGraft::apply(int slot, float* residual, int rows, float rms_eps, cudaStream_t stream) {
    if (!call_open_ || slot < 0 || slot >= kEngramMaxSlots || !slot_[slot].loaded || rows <= 0) { return; }
    const int n_cols  = meta_.n_cols();
    const int row_dim = meta_.row_dim();
    const std::size_t kv_rows = static_cast<std::size_t>(kEngramStreams + 1) * hidden;
    auto* host_rows = static_cast<std::uint16_t*>(host_rows_->data());
    auto* host_keep = static_cast<float*>(host_keep_->data());
    std::vector<std::int32_t> donor_ids;
    std::vector<float> row_sums;
    std::vector<std::int64_t> row_positions;
    std::vector<std::uint32_t> row_sequences;
    std::vector<std::vector<std::int32_t>> row_donor_ids;

    for (int t0 = 0; t0 < rows; t0 += kEngramTile) {
        const int tn = std::min(kEngramTile, rows - t0);
        ids_scratch_.clear();
        row_ids_scratch_.assign(static_cast<std::size_t>(tn) * n_cols, -1);
        row_sums.assign(static_cast<std::size_t>(tn), 0.0F);
        row_positions.assign(static_cast<std::size_t>(tn), -1);
        row_sequences.assign(static_cast<std::size_t>(tn), 0);
        row_donor_ids.assign(static_cast<std::size_t>(tn), {});
        std::fill(host_keep, host_keep + tn, 0.0F);
        const bool skip = spec_.prefill_only && rows == 1;
        if (!skip) {
            for (int local = 0; local < tn; ++local) {
                const int r = t0 + local;
                const EngramSeg* seg = nullptr;
                for (const auto& s : call_segs_) {
                    if (r >= s.row0 && r < s.row0 + s.rows) { seg = &s; break; }
                }
                if (!seg) { continue; }
                const int in_segment = r - seg->row0;
                const std::int64_t position = seg->pos0 + in_segment;
                row_positions[static_cast<std::size_t>(local)] = position;
                row_sequences[static_cast<std::size_t>(local)] = seg->sequence;
                const auto segment_tokens = call_tokens_.subspan(
                    static_cast<std::size_t>(seg->tok_offset), static_cast<std::size_t>(seg->rows));
                const bool dead =
                    !bridge(seg->sequence, position, segment_tokens, seg->pos0, donor_ids);
                if (dead) {
                    ++dead_rows_;
                    continue;
                }
                row_donor_ids[static_cast<std::size_t>(local)] = donor_ids;
                std::int32_t* ids = row_ids_scratch_.data() + static_cast<std::size_t>(local) * n_cols;
                engram_hash_donor_ids(meta_, slot, donor_ids.data(), static_cast<int>(donor_ids.size()),
                                      spec_.mode, spec_.shuffle_seed, ids);
                host_keep[local] = 1.0F;
                for (int c = 0; c < n_cols; ++c) {
                    if (ids[c] >= 0 && static_cast<std::uint64_t>(ids[c]) < meta_.n_rows) {
                        ids_scratch_.push_back(static_cast<std::uint64_t>(ids[c]));
                    }
                }
            }
        }
        if (ids_scratch_.empty()) {
            std::fill(host_rows, host_rows + static_cast<std::size_t>(tn) * row_dim, std::uint16_t{0});
        } else {
            raw_weights_.resize(ids_scratch_.size() * static_cast<std::size_t>(meta_.head_dim));
            raw_scales_.resize(ids_scratch_.size() * static_cast<std::size_t>(meta_.head_dim / 32));
            weights_->read_rows(ids_scratch_, raw_weights_);
            scales_->read_rows(ids_scratch_, raw_scales_);
            rows_fetched_ += ids_scratch_.size();
            std::fill(host_rows, host_rows + static_cast<std::size_t>(tn) * row_dim, std::uint16_t{0});
            const auto& lut = e4m3_table();
            std::size_t cursor = 0;
            for (int local = 0; local < tn; ++local) {
                if (host_keep[local] == 0.0F) { continue; }
                const std::int32_t* ids = row_ids_scratch_.data() + static_cast<std::size_t>(local) * n_cols;
                std::uint16_t* out      = host_rows + static_cast<std::size_t>(local) * row_dim;
                for (int c = 0; c < n_cols; ++c) {
                    if (ids[c] < 0 || static_cast<std::uint64_t>(ids[c]) >= meta_.n_rows) { continue; }
                    const std::uint8_t* w = raw_weights_.data() + cursor * meta_.head_dim;
                    const std::uint8_t* s = raw_scales_.data() + cursor * (meta_.head_dim / 32);
                    ++cursor;
                    for (int blk = 0; blk < meta_.head_dim / 32; ++blk) {
                        const float scale = e8m0_to_float(s[blk]);
                        for (int j = 0; j < 32; ++j) {
                            const float value =
                                lut[w[blk * 32 + j]] * scale;
                            row_sums[static_cast<std::size_t>(local)] += value;
                            out[static_cast<std::size_t>(c) * meta_.head_dim + blk * 32 + j] =
                                float_to_half(value);
                        }
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_rows_.p, host_rows,
                                   static_cast<std::size_t>(tn) * row_dim * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev_keep_.p, host_keep, static_cast<std::size_t>(tn) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        const float alpha = 1.0F, beta = 0.0F;
        if (cublasSetStream(blas_, stream) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("engram graft: cuBLAS stream refused");
        }
        const auto status = cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(kv_rows), tn,
                                         row_dim, &alpha, slot_[slot].kv.p, CUDA_R_16F, row_dim,
                                         dev_rows_.p, CUDA_R_16F, row_dim, &beta, dev_kv_.p, CUDA_R_32F,
                                         static_cast<int>(kv_rows), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("engram graft: cuBLAS projection failed");
        }
        engram_graft_apply(static_cast<const float*>(dev_kv_.p),
                           static_cast<const float*>(slot_[slot].gate.p),
                           static_cast<const float*>(dev_keep_.p), tn, hidden, rms_eps, slot_[slot].tau,
                           slot_[slot].alpha, spec_.stream_mask[0], spec_.stream_mask[1],
                           spec_.stream_mask[2],
                           residual + static_cast<std::size_t>(t0) * kEngramStreams * hidden,
                           static_cast<float*>(dev_gates_.p), static_cast<float*>(dev_h_.p),
                           static_cast<float*>(dev_h_post_.p), stream);
        CUDA_CHECK(cudaMemcpyAsync(host_gates_.data(), dev_gates_.p,
                                   static_cast<std::size_t>(tn) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        if (trace_h_.is_open()) {
            CUDA_CHECK(cudaMemcpyAsync(host_h_.data(), dev_h_.p,
                                       static_cast<std::size_t>(tn) * hidden * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_h_post_.data(), dev_h_post_.p,
                                       static_cast<std::size_t>(tn) * hidden * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int local = 0; local < tn; ++local) {
            const float gate = host_gates_[static_cast<std::size_t>(local)];
            if (gate > 0.0F) { ++gate_fires_; }
            if (trace_h_.is_open()) {
                const std::int64_t position = row_positions[static_cast<std::size_t>(local)];
                trace_h_.write(reinterpret_cast<const char*>(&position), sizeof(position));
                trace_h_.write(reinterpret_cast<const char*>(&host_keep[local]), sizeof(float));
                trace_h_.write(reinterpret_cast<const char*>(&gate), sizeof(float));
                trace_h_.write(reinterpret_cast<const char*>(
                                   host_h_.data() + static_cast<std::size_t>(local) * hidden),
                               static_cast<std::streamsize>(hidden) * sizeof(float));
                trace_h_.write(reinterpret_cast<const char*>(
                                   host_h_post_.data() + static_cast<std::size_t>(local) * hidden),
                               static_cast<std::streamsize>(hidden) * sizeof(float));
            }
            if (trace_.is_open()) {
                trace_ << row_sequences[static_cast<std::size_t>(local)] << ' '
                       << row_positions[static_cast<std::size_t>(local)] << ' '
                       << host_keep[local] << ' ' << gate << ' '
                       << row_sums[static_cast<std::size_t>(local)];
                const std::int32_t* ids =
                    row_ids_scratch_.data() + static_cast<std::size_t>(local) * n_cols;
                for (int c = 0; c < n_cols; ++c) { trace_ << ' ' << ids[c]; }
                const auto& donor = row_donor_ids[static_cast<std::size_t>(local)];
                trace_ << " | " << donor.size();
                for (const std::int32_t id : donor) { trace_ << ' ' << id; }
                trace_ << '\n';
            }
        }
    }
}

} // namespace ninfer::models::mistral5

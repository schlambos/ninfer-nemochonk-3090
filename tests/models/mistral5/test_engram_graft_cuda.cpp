// Engram graft CUDA-path regressions (this sprint): GPU hash vs the CPU oracle head by head,
// VRAM row-cache gathers byte-identical to direct file reads (including evicted re-reads), and
// prepared (hash/cache/gather) rows byte-identical to the eager oracle's staged rows.
// Needs the real artifact tokenizer and adapter manifest; exits 77 when either is unset.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/engram_graft.h"
#include "models/mistral5/model.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cublas_v2.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace fi = ninfer::models::qwen3_5::frontend;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }
void expect(bool ok, const std::string& what) {
    if (!ok) { fail(what); }
}

std::string slurp(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fail("cannot read " + path.string()); }
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

std::shared_ptr<const fi::Tokenizer> artifact_tokenizer(const char* artifact) {
    artifact::Reader reader(artifact);
    const auto& resources = reader.directory().component("text").resources;
    const auto read = [&](const char* role) {
        const auto bytes = reader.read_object(resources.at(role));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    std::string json = read("tokenizer.json"), config = read("tokenizer_config.json"),
                generation = read("generation_config.json");
    return std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{json, config, generation});
}

std::unique_ptr<fi::Tokenizer> donor_tokenizer(const std::filesystem::path& manifest) {
    const auto j = nlohmann::json::parse(slurp(manifest));
    std::filesystem::path vocab = j.at("donor_vocab").get<std::string>();
    if (!vocab.is_absolute()) { vocab = manifest.parent_path() / vocab; }
    auto json = vocab;
    if (std::filesystem::is_directory(json)) { json = json / "tokenizer.json"; }
    auto config = json.parent_path() / "tokenizer_config.json";
    auto generation = json.parent_path() / "generation_config.json";
    return std::make_unique<fi::Tokenizer>(
        fi::TokenizerResources{slurp(json), slurp(config),
                               std::filesystem::exists(generation) ? slurp(generation) : "{}"});
}

std::vector<std::int32_t> tokenize(const fi::Tokenizer& tokenizer, std::string_view text) {
    fi::EncodeOptions options;
    options.parse_added_tokens = false;
    const auto ids = tokenizer.encode(text, options);
    return std::vector<std::int32_t>(ids.begin(), ids.end());
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    const char* manifest = std::getenv("NINFER_ENGRAM_MANIFEST");
    if (!artifact || !manifest) {
        std::cout << "SKIP Engram graft CUDA unit: env unset\n";
        return 77;
    }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        Model model;
        model.frontend.tokenizer = artifact_tokenizer(artifact);
        const auto& recipient = *model.frontend.tokenizer;
        auto donor = donor_tokenizer(manifest);
        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { fail("cublasCreate failed"); }
        EngramGraft graft(manifest, model, 2, blas);
        const int n_cols = graft.meta().n_cols();
        expect(n_cols == 24, "expected 24 hash columns");

        // --- GPU hash vs CPU oracle, all 24 heads, both modes, boundary windows ---
        std::uint64_t hash_windows = 0, hash_mismatches = 0;
        std::vector<std::vector<std::int32_t>> windows;
        for (const char* text : {"The capital of France is Paris, a city on the Seine.",
                                 "Rocket and code: fn main() { println!(\"hi\"); } 1234567890",
                                 "Watt condenser photosynthesis NADPH chlorophyll light energy"}) {
            auto ids = tokenize(*donor, text);
            windows.push_back(ids);
            windows.emplace_back(ids.begin(), ids.begin() + std::min<std::size_t>(1, ids.size()));
            windows.emplace_back(ids.begin(), ids.begin() + std::min<std::size_t>(3, ids.size()));
            windows.emplace_back(ids.begin(), ids.begin() + std::min<std::size_t>(4, ids.size()));
        }
        windows.push_back({});
        windows.push_back({0});
        windows.push_back({2, 2, 2, 2});
        windows.push_back({129279, 129278, 129277, 129276, 129275});
        windows.push_back({200000, 5, 6, 7});   // donor id past the token map -> compressed -1
        windows.push_back({5, 200000, 6, 7, 8});
        std::int32_t dead_donor = -1;
        for (std::size_t i = 0; i < graft.meta().token_map.size(); ++i) {
            if (graft.meta().token_map[i] < 0) { dead_donor = std::int32_t(i); break; }
        }
        if (dead_donor >= 0) { windows.push_back({dead_donor, 11, 12, 13, 14}); }
        for (const auto mode : {EngramGraftMode::TrueHash, EngramGraftMode::ShuffledHash}) {
            for (const auto& window : windows) {
                std::vector<std::int32_t> expected(std::size_t(n_cols), -7), got(std::size_t(n_cols), -7);
                engram_hash_donor_ids(graft.meta(), 0, window.data(), int(window.size()), mode,
                                      graft.spec().shuffle_seed, expected.data());
                expect(graft.hash_gpu_ids(0, window, mode, graft.spec().shuffle_seed, got.data()),
                       "hash_gpu_ids failed");
                ++hash_windows;
                for (int c = 0; c < n_cols; ++c) {
                    if (expected[std::size_t(c)] != got[std::size_t(c)]) { ++hash_mismatches; }
                }
            }
        }
        expect(hash_mismatches == 0, "GPU hash mismatches vs CPU oracle");

        // --- VRAM cache gathers vs direct file reads (>=10k rows, boundary rows) ---
        std::mt19937_64 rng(3932);
        std::vector<std::int32_t> rows;
        for (int i = 0; i < 12000; ++i) {
            rows.push_back(std::int32_t(rng() % graft.meta().n_rows));
        }
        for (int c = 0; c < n_cols; ++c) {
            rows.push_back(std::int32_t(graft.meta().offsets[std::size_t(c)]));
            rows.push_back(std::int32_t(graft.meta().offsets[std::size_t(c)] +
                                         graft.meta().primes[std::size_t(c)] - 1));
        }
        std::uint64_t cache_rows = 0, cache_mismatches = 0;
        std::vector<float> direct(256);
        std::vector<std::uint16_t> bits(256);
        const auto check_row = [&](std::int32_t row) {
            expect(graft.read_table_row_direct(row, direct.data()), "direct row read failed");
            expect(graft.read_table_row_cached(row, bits.data()), "cached row read failed");
            ++cache_rows;
            for (int j = 0; j < 256; ++j) {
                if (bits[std::size_t(j)] != engram_float_to_half(direct[std::size_t(j)])) {
                    ++cache_mismatches;
                }
            }
        };
        for (const auto row : rows) { check_row(row); }
        expect(cache_mismatches == 0, "cache gather mismatches vs direct reads");
        // Second pass over a prefix: served from cache (hit-rate accounting must move).
        const auto before = graft.stats();
        for (int i = 0; i < 1000; ++i) { check_row(rows[std::size_t(i)]); }
        const auto after = graft.stats();
        expect(after.cache_hits > before.cache_hits, "second pass produced no cache hits");

        // --- Evicted re-reads under a tiny cache (separate graft, 128 slots) ---
        std::filesystem::path small_manifest;
        {
            const auto j = nlohmann::json::parse(slurp(manifest));
            auto out = j;
            const auto resolve = [&](const char* key) {
                std::filesystem::path v = j.at(key).get<std::string>();
                if (!v.is_absolute()) {
                    v = std::filesystem::path(manifest).parent_path() / v;
                }
                out[key] = v.string();
            };
            for (const char* key : {"meta_json", "token_map", "kv_bin", "gate_bin"}) {
                if (j.contains(key)) { resolve(key); }
            }
            out["cache_slots"] = 128;
            small_manifest = std::filesystem::path(manifest).parent_path() /
                             "engram_graft_test_small.json";
            std::ofstream f(small_manifest);
            f << out.dump(2);
        }
        std::uint64_t evict_rows = 0;
        {
            EngramGraft small(small_manifest, model, 1, blas);
            std::vector<std::int32_t> erows;
            for (int i = 0; i < 2000; ++i) {
                erows.push_back(std::int32_t(rng() % small.meta().n_rows));
            }
            std::vector<float> d2(256);
            std::vector<std::uint16_t> b2(256);
            for (const auto row : erows) {
                expect(small.read_table_row_direct(row, d2.data()), "small direct failed");
                expect(small.read_table_row_cached(row, b2.data()), "small cached failed");
                ++evict_rows;
                for (int j = 0; j < 256; ++j) {
                    expect(b2[std::size_t(j)] == engram_float_to_half(d2[std::size_t(j)]),
                           "eviction-pass row mismatch");
                }
            }
            for (int i = 0; i < 500; ++i) { // re-read after eviction pressure
                const auto row = erows[std::size_t(i)];
                expect(small.read_table_row_direct(row, d2.data()), "small re-read direct failed");
                expect(small.read_table_row_cached(row, b2.data()), "small re-read cached failed");
                ++evict_rows;
                for (int j = 0; j < 256; ++j) {
                    expect(b2[std::size_t(j)] == engram_float_to_half(d2[std::size_t(j)]),
                           "evicted re-read mismatch");
                }
            }
            expect(small.stats().cache_evictions > 0, "tiny cache recorded no evictions");
            std::error_code ec;
            std::filesystem::remove(small_manifest, ec);
        }

        // --- Prepared rows (GPU hash/cache/gather) vs eager oracle staged rows ---
        std::uint64_t prepared_rows = 0, prepared_mismatches = 0;
        const auto tokens = tokenize(recipient, "Question: Which planet is known as the Red Planet?\nAnswer:");
        graft.reset(0);
        graft.observe(0, tokens, 0);
        std::vector<float> oracle(std::size_t(graft.meta().row_dim()));
        std::vector<std::uint16_t> prepared(std::size_t(graft.meta().row_dim()));
        for (std::int64_t pos = 0; pos < std::int64_t(tokens.size()); ++pos) {
            bool dead_o = false, dead_p = false;
            expect(graft.fetch_row(0, pos, tokens, 0, oracle.data(), dead_o), "oracle fetch failed");
            expect(graft.fetch_row_prepared(0, pos, tokens, 0, prepared.data(), dead_p),
                   "prepared fetch failed");
            expect(dead_o == dead_p, "prepared dead mismatch");
            ++prepared_rows;
            for (int j = 0; j < graft.meta().row_dim(); ++j) {
                if (prepared[std::size_t(j)] != engram_float_to_half(oracle[std::size_t(j)])) {
                    ++prepared_mismatches;
                }
            }
        }
        expect(prepared_mismatches == 0, "prepared row mismatches vs eager oracle");

        const auto st = graft.stats();
        std::cout << "hash_windows=" << hash_windows << " hash_mismatches=" << hash_mismatches
                  << " cache_rows=" << cache_rows << " cache_mismatches=" << cache_mismatches
                  << " evict_rows=" << evict_rows << " prepared_rows=" << prepared_rows
                  << " prepared_mismatches=" << prepared_mismatches
                  << " cache_hits=" << st.cache_hits << " cache_misses=" << st.cache_misses
                  << " evictions=" << st.cache_evictions << " PASS\n";
        cublasDestroy(blas);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL engram graft CUDA unit: " << e.what() << "\n";
        return 1;
    }
}

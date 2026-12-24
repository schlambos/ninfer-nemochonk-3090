// Engram graft CPU/GPU unit regressions: split UTF-8 bridge, hash agreement with the donor
// tokenizer, packed-decode segment isolation and per-sequence reset. Needs the real artifact
// tokenizer and adapter manifest; exits 77 when either environment variable is unset.
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_buffer.h"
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
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace fi = ninfer::models::qwen3_5::frontend;

constexpr int hidden = Nano::hidden;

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

bool valid_utf8(std::string_view text) {
    const auto cont = [&](std::size_t i) {
        return i < text.size() && (static_cast<unsigned char>(text[i]) & 0xC0U) == 0x80U;
    };
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80U) { ++i; continue; }
        if (c >= 0xC2U && c <= 0xDFU) {
            if (!cont(i + 1)) { return false; }
            i += 2;
            continue;
        }
        if (c >= 0xE0U && c <= 0xEFU) {
            if (i + 2 >= text.size() || !cont(i + 2)) { return false; }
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
            if (i + 3 >= text.size() || !cont(i + 2) || !cont(i + 3)) { return false; }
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

std::vector<fi::DecodedTokenView> validate_positions(
    const fi::Tokenizer& recipient, const fi::Tokenizer& donor, const EngramGraft& graft,
    std::uint32_t sequence, const std::vector<std::int32_t>& tokens) {
    const int window = std::max(1, graft.spec().window_tokens);
    const int n_cols = graft.meta().n_cols();
    std::vector<fi::DecodedTokenView> pieces(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) { pieces[i] = recipient.decoded_token(tokens[i]); }
    const auto is_valid = [&](std::int32_t t) {
        return t >= 0 && static_cast<std::size_t>(t) < recipient.vocab_size() &&
               !recipient.is_special_token(t);
    };
    std::size_t alive = 0;
    for (std::int64_t pos = 0; pos < static_cast<std::int64_t>(tokens.size()); ++pos) {
        bool expected_dead = !is_valid(tokens[static_cast<std::size_t>(pos)]);
        std::string bytes;
        if (!expected_dead) {
            int count = 0;
            for (std::int64_t q = pos; q >= 0 && count < window; --q) {
                const auto t = tokens[static_cast<std::size_t>(q)];
                if (!is_valid(t)) { break; }
                const auto& p = pieces[static_cast<std::size_t>(q)];
                bytes.insert(0, p.bytes);
                ++count;
            }
            expected_dead = bytes.empty() || !valid_utf8(bytes);
        }
        std::vector<std::int32_t> rows(static_cast<std::size_t>(n_cols), -1);
        bool dead = false;
        expect(graft.bridge_rows(sequence, pos, tokens, 0, 0, rows.data(), dead),
               "bridge_rows returned false");
        expect(dead == expected_dead, "bridge dead mismatch at pos " + std::to_string(pos));
        if (dead) { continue; }
        ++alive;
        fi::EncodeOptions options;
        options.parse_added_tokens = false;
        const auto ids = donor.encode(bytes, options);
        std::vector<std::int32_t> ds(ids.begin(), ids.end());
        std::vector<std::int32_t> expected(static_cast<std::size_t>(n_cols), -1);
        engram_hash_donor_ids(graft.meta(), 0, ds.data(), static_cast<int>(ds.size()), graft.spec().mode,
                              graft.spec().shuffle_seed, expected.data());
        expect(rows == expected, "bridge hash mismatch at pos " + std::to_string(pos));
        for (const auto row : rows) {
            expect(row >= 0 && static_cast<std::uint64_t>(row) < graft.meta().n_rows,
                   "row outside table");
        }
    }
    return alive ? pieces : pieces; // keep result use; actual checks above
}

std::vector<std::string> read_new_lines(const std::filesystem::path& path, std::size_t& offset) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::size_t>(f.tellg());
    f.seekg(static_cast<std::streamoff>(offset));
    std::string chunk(size - offset, '\0');
    if (!chunk.empty()) { f.read(chunk.data(), static_cast<std::streamsize>(chunk.size())); }
    offset = size;
    std::vector<std::string> lines;
    std::istringstream in(chunk);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '#') { lines.push_back(line); }
    }
    return lines;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    const char* manifest = std::getenv("NINFER_ENGRAM_MANIFEST");
    if (!artifact || !manifest) {
        std::cout << "SKIP Engram graft unit: NINFER_MISTRAL5_ARTIFACT or NINFER_ENGRAM_MANIFEST unset\n";
        return 77;
    }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        Model model;
        model.frontend.tokenizer = artifact_tokenizer(artifact);
        const auto& recipient = *model.frontend.tokenizer;
        auto donor = donor_tokenizer(manifest);
        const auto trace_path = std::filesystem::temp_directory_path() /
                                ("ninfer_engram_unit_trace_" + std::to_string(getpid()));
        std::filesystem::remove(trace_path);
        setenv("NINFER_ENGRAM_TRACE", trace_path.c_str(), 1);
        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { fail("cublasCreate failed"); }
        struct Guard {
            cublasHandle_t h;
            std::filesystem::path p;
            ~Guard() {
                cublasDestroy(h);
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } guard{blas, trace_path};
        EngramGraft graft(manifest, model, 2, blas);

        // Exact failing prompt and a multilingual/emoji set: invalid UTF-8 windows are dead,
        // valid windows encode to the donor tokenizer and hash identically.
        const std::vector<std::string> prompts = {
            "Rocket 🚀 and 🧑🏽‍💻; 🐈‍⬛!",
            "Quelle est la capitale du Pérou ?  café e\u0301",
            "北京、東京、日本語。什么是光合作用？",
            "Tab\t\t  left  \r\n  next\n\nend   ",
            "العربية हिन्दी Ελληνικά １２３！",
            "A 🦦   三 🦜 z /test/foo.py:32\n\t",
        };
        std::size_t alive_total = 0;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto tokens = tokenize(recipient, prompts[i]);
            graft.reset(0);
            graft.observe(0, tokens, 0);
            const auto& pieces = validate_positions(recipient, *donor, graft, 0, tokens);
            std::size_t alive = 0;
            std::vector<std::int32_t> rows(static_cast<std::size_t>(graft.meta().n_cols()), -1);
            for (std::int64_t pos = 0; pos < static_cast<std::int64_t>(tokens.size()); ++pos) {
                bool dead = false;
                graft.bridge_rows(0, pos, tokens, 0, 0, rows.data(), dead);
                alive += dead ? 0 : 1;
            }
            alive_total += alive;
            if (i == 0) {
                expect(alive > 0, "rocket prompt must have a completable donor window");
                const std::string p2(pieces[2].bytes);
                std::string p23(p2);
                p23.append(pieces[3].bytes);
                expect(!valid_utf8(p23) || !valid_utf8(p2),
                       "rocket prompt should expose a split UTF-8 boundary");
            }
        }
        expect(alive_total > 0, "multilingual set produced no live windows");

        // Packed two-sequence decode must equal each sequence run separately (row ids, donor
        // ids, row sums and gates), and reset must clear a sequence's history.
        const auto prompt_a = tokenize(recipient, "Question: Which planet is known as the Red Planet?\nAnswer:");
        const auto prompt_b = tokenize(recipient, "Question: Write a short poem about the sea.\nAnswer:");
        const std::int32_t next_a = tokenize(recipient, " Mars").front();
        const std::int32_t next_b = tokenize(recipient, " Waves").front();
        graft.reset(0);
        graft.reset(1);
        graft.observe(0, prompt_a, 0);
        graft.observe(1, prompt_b, 0);
        const std::vector<std::int32_t> flat{next_a, next_b};
        const std::vector<EngramSeg> packed{
            EngramSeg{0, 0, 1, 0, static_cast<std::int64_t>(prompt_a.size())},
            EngramSeg{1, 1, 1, 1, static_cast<std::int64_t>(prompt_b.size())}};
        DeviceBuffer residual2(2 * kEngramStreams * hidden * sizeof(float));
        CUDA_CHECK(cudaMemset(residual2.p, 0, residual2.bytes));
        std::size_t offset = 0;
        read_new_lines(trace_path, offset); // header if already flushed
        graft.begin_call(flat, packed);
        graft.apply(0, static_cast<float*>(residual2.p), 2, 1e-5F, nullptr);
        graft.end_call();
        auto packed_lines = read_new_lines(trace_path, offset);
        expect(packed_lines.size() == 2, "packed trace two rows");
        DeviceBuffer residual1(kEngramStreams * hidden * sizeof(float));
        CUDA_CHECK(cudaMemset(residual1.p, 0, residual1.bytes));
        auto run_one = [&](std::uint32_t sequence, std::int32_t token, std::int64_t pos) {
            const std::array<std::int32_t, 1> one{token};
            const std::array<EngramSeg, 1> seg{EngramSeg{sequence, 0, 1, 0, pos}};
            graft.begin_call(one, seg);
            graft.apply(0, static_cast<float*>(residual1.p), 1, 1e-5F, nullptr);
            graft.end_call();
            auto lines = read_new_lines(trace_path, offset);
            expect(lines.size() == 1, "single trace one row");
            return lines.front();
        };
        const auto single_a = run_one(0, next_a, static_cast<std::int64_t>(prompt_a.size()));
        const auto single_b = run_one(1, next_b, static_cast<std::int64_t>(prompt_b.size()));
        expect(packed_lines[0] == single_a, "packed sequence 0 differs from separate run");
        expect(packed_lines[1] == single_b, "packed sequence 1 differs from separate run");

        const auto fresh = tokenize(recipient, "Completely unrelated zebra text 9999");
        graft.reset(1);
        graft.observe(1, fresh, 0);
        graft.reset(0);
        graft.observe(0, fresh, 0);
        std::vector<std::int32_t> after(static_cast<std::size_t>(graft.meta().n_cols())),
            original(static_cast<std::size_t>(graft.meta().n_cols()));
        bool dead_after = false, dead_original = false;
        graft.bridge_rows(1, 0, fresh, 0, 0, after.data(), dead_after);
        graft.bridge_rows(0, 0, fresh, 0, 0, original.data(), dead_original);
        expect(dead_after == dead_original && after == original,
               "reset sequence sees fresh history only");
        std::cout << "PASS Engram graft unit: prompts=" << prompts.size()
                  << " live_windows=" << alive_total << " packed_rows_identical=2\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL Engram graft unit: " << e.what() << '\n';
        return 1;
    }
}

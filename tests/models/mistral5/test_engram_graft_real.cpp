// Engram graft real-model regressions: single-chunk vs wide prefill gate parity and packed
// decode sequence isolation. Needs NINFER_MISTRAL5_ARTIFACT, NINFER_MISTRAL5_EXPERTS (host) and
// NINFER_ENGRAM_MANIFEST; exits 77 when unset.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/model.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "../real_test_env.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <unistd.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace fi = ninfer::models::qwen3_5::frontend;

void expect(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

std::vector<std::int32_t> encode_text(const fi::Tokenizer& tok, std::string_view text) {
    fi::EncodeOptions options;
    options.parse_added_tokens = false;
    const auto ids = tok.encode(text, options);
    return std::vector<std::int32_t>(ids.begin(), ids.end());
}

struct TraceLine {
    std::vector<std::string> fields;
    std::string raw;
    std::int64_t pos() const { return std::stoll(fields.at(1)); }
    std::uint32_t sequence() const { return static_cast<std::uint32_t>(std::stoul(fields.at(0))); }
    double gate() const { return std::stod(fields.at(3)); }
    std::string key_without_gate() const {
        std::string out;
        for (std::size_t i = 0; i < fields.size(); ++i) {
            if (i == 3) { continue; }
            if (!out.empty()) { out += ' '; }
            out += fields[i];
        }
        return out;
    }
};

std::vector<TraceLine> read_new(const std::filesystem::path& path, std::size_t& offset) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return {}; }
    const auto size = static_cast<std::size_t>(f.tellg());
    if (size <= offset) { offset = size; return {}; }
    f.seekg(static_cast<std::streamoff>(offset));
    std::string chunk(size - offset, '\0');
    f.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    offset = size;
    std::vector<TraceLine> out;
    std::istringstream in(chunk);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        TraceLine t;
        t.raw = line;
        std::istringstream ls(line);
        std::string field;
        while (ls >> field) { t.fields.push_back(field); }
        out.push_back(std::move(t));
    }
    return out;
}

std::vector<std::uint16_t> logits_bits(Executor& ex, int rows) {
    const Tensor logits = ex.logits(static_cast<std::uint32_t>(rows));
    const auto vocab = static_cast<std::size_t>(logits.ne[0]);
    std::vector<std::uint16_t> raw(vocab * static_cast<std::size_t>(rows));
    CUDA_CHECK(cudaStreamSynchronize(ex.head_stream()));
    CUDA_CHECK(cudaMemcpy(raw.data(), logits.data, raw.size() * sizeof(raw[0]),
                          cudaMemcpyDeviceToHost));
    return raw;
}

double max_abs_logit_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    expect(a.size() == b.size(), "logit sizes differ");
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[i]));
        const float y = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[i]));
        worst = std::max(worst, static_cast<double>(std::fabs(x - y)));
    }
    return worst;
}

std::int32_t argmax_row(const std::vector<std::uint16_t>& bits, std::size_t row, std::size_t vocab) {
    std::size_t best = 0;
    float best_v = -1e30F;
    for (std::size_t v = 0; v < vocab; ++v) {
        const auto bit = bits[row * vocab + v];
        const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bit));
        if (f > best_v) { best_v = f; best = v; }
    }
    return static_cast<std::int32_t>(best);
}

struct RunConfig {
    std::uint32_t sequences = 1;
    std::uint32_t prefill_chunk = 512;
    std::uint32_t max_context = 8192;
    std::string trace_path;
};

Options make_options(const RunConfig& cfg, const char* manifest) {
    Options options;
    options.max_context = cfg.max_context;
    options.sequences = cfg.sequences;
    options.prefill_chunk = cfg.prefill_chunk;
    options.engram_graft = manifest;
    options.holds = true;
    return options;
}

} // namespace

int main() {
    using namespace ninfer;
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    const char* manifest = std::getenv("NINFER_ENGRAM_MANIFEST");
    if (!artifact || !manifest) {
        std::cout << "SKIP Engram graft real: NINFER_MISTRAL5_ARTIFACT or NINFER_ENGRAM_MANIFEST unset\n";
        return 77;
    }
    try {
        DeviceContext device(0);
        device.bind_to_current_thread();
        const artifact::Reader reader(artifact);
        const auto placement = ninfer::test::experts_from_env("NINFER_MISTRAL5_EXPERTS");
        auto model = models::mistral5::load(
            reader, artifact, placement, std::optional<std::uint64_t>(20000ULL << 20), {},
            std::nullopt, 8192, 2048, -1, true, false, false, false, false, 0, false, {}, device,
            nullptr, false, {}, true, true);
        const auto& tokenizer = *model->frontend.tokenizer;
        const auto trace_base = std::filesystem::temp_directory_path() /
                                ("ninfer_engram_real_trace_" + std::to_string(getpid()));

        // A long prompt (>512 tokens) that contains rare proper names so the true-hash gate fires.
        std::string long_text;
        while (static_cast<int>(encode_text(tokenizer, long_text).size()) < 700) {
            long_text +=
                "Question: The xyloquartz observatory on planet Zephyria-749 recorded the rare "
                "nebula and compared its spectrum with the lucent caldera.\nAnswer: Nebula\n";
        }
        const auto long_tokens = encode_text(tokenizer, long_text);
        expect(long_tokens.size() > 512, "long prompt must exceed the wide chunk");

        const auto trace_wide = trace_base.string() + "_wide";
        const auto trace_single = trace_base.string() + "_single";
        std::vector<TraceLine> wide_trace, single_trace;
        {
            setenv("NINFER_ENGRAM_TRACE", trace_wide.c_str(), 1);
            RunConfig cfg{1, 512, 8192, trace_wide};
            Executor ex(*model, device, make_options(cfg, manifest));
            ex.warm_up();
            std::size_t off = 0;
            ex.reset(0);
            ex.forward(0, long_tokens, 0);
            wide_trace = read_new(trace_wide, off);
            expect(wide_trace.size() == long_tokens.size(), "wide trace row count");
        }
        {
            setenv("NINFER_ENGRAM_TRACE", trace_single.c_str(), 1);
            RunConfig cfg{1, 1024, 8192, trace_single};
            Executor ex(*model, device, make_options(cfg, manifest));
            ex.warm_up();
            std::size_t off = 0;
            ex.reset(0);
            ex.forward(0, long_tokens, 0);
            single_trace = read_new(trace_single, off);
            expect(single_trace.size() == long_tokens.size(), "single trace row count");
        }
        std::size_t wide_fires = 0, single_fires = 0, active_set_mismatch = 0;
        double max_gate_diff = 0;
        for (std::size_t i = 0; i < wide_trace.size(); ++i) {
            const auto& w = wide_trace[i];
            const auto& s = single_trace[i];
            expect(w.pos() == s.pos() && w.sequence() == s.sequence(), "trace positions differ");
            expect(w.key_without_gate() == s.key_without_gate(),
                   "wide vs single gate row keys differ at row " + std::to_string(i));
            max_gate_diff = std::max(max_gate_diff, std::fabs(w.gate() - s.gate()));
            const bool wf = w.gate() > 0.0, sf = s.gate() > 0.0;
            active_set_mismatch += wf != sf ? 1 : 0;
            wide_fires += wf ? 1 : 0;
            single_fires += sf ? 1 : 0;
        }
        std::cout << "wide_fires=" << wide_fires << " single_fires=" << single_fires
                  << " max_gate_diff=" << max_gate_diff
                  << " active_set_mismatch=" << active_set_mismatch << '\n' << std::flush;
        expect(wide_fires > 0 && single_fires > 0,
               "wide and single-chunk prompt gates must fire on eval-like prompt");
        expect(wide_fires == single_fires && active_set_mismatch == 0,
               "wide and single-chunk fire sets differ");
        expect(max_gate_diff <= 1e-3, "wide vs single-chunk gate parity exceeds 1e-3");

        // Two sequences with disjoint rare n-grams: packed decode must match separate decode.
        const std::string prompt_a_text =
            "Question: On planet Xyloq-731 the geologist found the mineral Vantorite near the "
            "quiet fjord.\nAnswer: Vantorite is a";
        const std::string prompt_b_text =
            "Question: The medieval chronicle of Brindlewick recounts how Queen Marisol built "
            "the amber bridge.\nAnswer: Queen Marisol";
        const auto prompt_a = encode_text(tokenizer, prompt_a_text);
        const auto prompt_b = encode_text(tokenizer, prompt_b_text);
        const std::int32_t next_a = encode_text(tokenizer, " rare").front();
        const std::int32_t next_b = encode_text(tokenizer, " amber").front();

        const auto trace_sep = trace_base.string() + "_sep";
        const auto trace_packed = trace_base.string() + "_packed";
        std::vector<std::uint16_t> logits_sep_a, logits_sep_b, logits_packed;
        std::vector<TraceLine> packed_decode_rows, sep_decode_rows;
        {
            setenv("NINFER_ENGRAM_TRACE", trace_sep.c_str(), 1);
            RunConfig cfg{2, 1024, 8192, trace_sep};
            Executor ex(*model, device, make_options(cfg, manifest));
            ex.warm_up();
            std::size_t off = 0;
            ex.reset(0);
            ex.reset(1);
            ex.forward(0, prompt_a, 0);
            ex.decode(std::array<std::uint32_t, 1>{0}, std::array<std::int32_t, 1>{next_a});
            logits_sep_a = logits_bits(ex, 1);
            ex.forward(1, prompt_b, 0);
            ex.decode(std::array<std::uint32_t, 1>{1}, std::array<std::int32_t, 1>{next_b});
            logits_sep_b = logits_bits(ex, 1);
            auto lines = read_new(trace_sep, off);
            for (const auto& l : lines) {
                if (l.pos() == static_cast<std::int64_t>(prompt_a.size()) && l.sequence() == 0) {
                    sep_decode_rows.push_back(l);
                }
                if (l.pos() == static_cast<std::int64_t>(prompt_b.size()) && l.sequence() == 1) {
                    sep_decode_rows.push_back(l);
                }
            }
        }
        {
            setenv("NINFER_ENGRAM_TRACE", trace_packed.c_str(), 1);
            RunConfig cfg{2, 1024, 8192, trace_packed};
            Executor ex(*model, device, make_options(cfg, manifest));
            ex.warm_up();
            std::size_t off = 0;
            ex.reset(0);
            ex.reset(1);
            ex.forward(0, prompt_a, 0);
            ex.forward(1, prompt_b, 0);
            ex.decode(std::array<std::uint32_t, 2>{0, 1},
                      std::array<std::int32_t, 2>{next_a, next_b});
            logits_packed = logits_bits(ex, 2);
            auto lines = read_new(trace_packed, off);
            for (const auto& l : lines) {
                if ((l.pos() == static_cast<std::int64_t>(prompt_a.size()) && l.sequence() == 0) ||
                    (l.pos() == static_cast<std::int64_t>(prompt_b.size()) && l.sequence() == 1)) {
                    packed_decode_rows.push_back(l);
                }
            }
        }
        expect(packed_decode_rows.size() == 2 && sep_decode_rows.size() == 2,
               "decode trace row count");
        for (std::size_t i = 0; i < 2; ++i) {
            expect(packed_decode_rows[i].sequence() == sep_decode_rows[i].sequence() &&
                       packed_decode_rows[i].pos() == sep_decode_rows[i].pos(),
                   "packed vs separate decode token/position differs");
            expect(packed_decode_rows[i].key_without_gate() == sep_decode_rows[i].key_without_gate(),
                   "packed vs separate decode row IDs differ (cross-sequence contamination)");
            expect(packed_decode_rows[i].gate() == sep_decode_rows[i].gate(),
                   "packed vs separate decode gate differs");
        }
        const auto vocab = static_cast<std::size_t>(models::mistral5::vocab);
        const double diff_a = max_abs_logit_diff(
            logits_sep_a, std::vector<std::uint16_t>(logits_packed.begin(),
                                                     logits_packed.begin() + logits_sep_a.size()));
        const double diff_b = max_abs_logit_diff(
            logits_sep_b, std::vector<std::uint16_t>(
                               logits_packed.begin() + logits_sep_a.size(), logits_packed.end()));
        expect(argmax_row(logits_sep_a, 0, vocab) == argmax_row(logits_packed, 0, vocab) &&
                   argmax_row(logits_sep_b, 0, vocab) == argmax_row(logits_packed, 1, vocab),
               "packed decode argmax differs from separate decode");
        std::cout << "packed_logit_max_diff_a=" << diff_a << " packed_logit_max_diff_b=" << diff_b
                  << '\n' << std::flush;
        expect(diff_a <= 1.0 && diff_b <= 1.0, "packed decode logits differ from separate decode");
        std::cout << "PASS Engram graft real: wide_fires=" << wide_fires
                  << " single_fires=" << single_fires
                  << " max_gate_diff=" << max_gate_diff << " packed_logit_max_diff="
                  << std::max(diff_a, diff_b) << '\n';
        std::error_code ec;
        for (const auto& p : {trace_wide, trace_single, trace_sep, trace_packed}) {
            std::filesystem::remove(p, ec);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL Engram graft real: " << e.what() << '\n';
        return 1;
    }
}

#include "models/inkling2/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/qtype.h"
#include "models/inkling2/situ.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
// After the bridge, which brings the CUDA host definitions fixed_point.cuh's qualifiers need.
#include "ops/common/fixed_point.cuh"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

namespace gguf = ops::gguf;

// Rows per task are a multiple of 16 (64 bytes of FP32 outputs). A [gate; up] task takes rows of
// one expert's gate or up, a down task the same rows of every CPU expert, so that no two tasks add
// to the same sums.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

} // namespace

CpuExperts::CpuExperts(std::vector<CpuExpertLayer> layers,
                       std::vector<std::vector<float>> gate_up_scales, int hidden, int width,
                       int top_k, float gate_cap, float up_cap)
    : layers_(std::move(layers)), gate_up_scales_(std::move(gate_up_scales)), hidden_(hidden),
      width_(width), top_k_(top_k), gate_cap_(gate_cap), up_cap_(up_cap),
      backend_(ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic)) {
    if (hidden <= 0 || width <= 0 || hidden % 32 != 0 || width % 32 != 0 || top_k <= 0 ||
        gate_up_scales_.size() != layers_.size()) {
        throw std::invalid_argument("Inkling 2 CPU experts: invalid expert geometry");
    }
}

bool CpuExperts::computes(const CpuExpertLayer& layer, int hidden, int width) noexcept {
    const auto fits = [](QType format, int k) {
        return ops::gguf_cpu_supported(format) && k % gguf_block_shape(format).elements == 0;
    };
    return fits(layer.gate_up, hidden) && fits(layer.down, width);
}

std::size_t CpuExperts::activation_bytes(int tokens) const {
    return gguf::vector_activation_bytes(hidden_, tokens);
}
std::size_t CpuExperts::weight_bytes(int tokens) const { return std::size_t(tokens) * top_k_ * 4; }
std::size_t CpuExperts::input_bytes() const {
    return activation_bytes(kMaxTokens) + weight_bytes(kMaxTokens);
}
std::size_t CpuExperts::product_bytes() const { return std::size_t(kMaxTokens) * hidden_ * 8; }

bool CpuExperts::supports(std::size_t layer) const {
    return layer < layers_.size() && computes(layers_[layer], hidden_, width_);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock                 = std::chrono::steady_clock;
    const auto started          = Clock::now();
    const CpuExpertLayer& layer = layers_.at(work.layer);
    const int pairs  = int(work.ids.size());
    const int tokens = pairs / top_k_;
    if (pairs % top_k_ != 0 || tokens < 1 || tokens > kMaxTokens) {
        throw std::invalid_argument("Inkling 2 CPU experts: a call of 1 to 64 tokens");
    }
    const auto* base    = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const auto* codes   = reinterpret_cast<const std::int8_t*>(base);
    const auto* ds      = reinterpret_cast<const std::uint16_t*>(
        base + gguf::vector_activation_scales_offset(hidden_, tokens));
    const auto* weights = reinterpret_cast<const float*>(base + activation_bytes(tokens));
    auto* sums          = reinterpret_cast<std::uint64_t*>(work.products);
    std::memset(sums, 0, std::size_t(tokens) * hidden_ * 8);

    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    for (std::size_t i = 0; i < count; ++i) {
        Job& job   = jobs_[i];
        job.expert = work.experts[i];
        job.pairs.clear();
        job.tokens.clear();
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != job.expert) { continue; }
            job.pairs.push_back(p);
            job.tokens.push_back(p / top_k_);
        }
        if (job.pairs.empty() || work.blobs[i].size() < 2) {
            throw std::invalid_argument("Inkling 2 CPU experts: an expert without pairs or blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.down    = reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), hidden_);
        job.middle.fit(int(n), width_);
        job.input.load_q8_1(layer.gate_up, codes, ds, job.tokens);
        job.middle.reset(layer.down, int(n));
        job.gate.resize(n * width_);
        job.up.resize(n * width_);
        job.middle_bf16.resize(n * width_);
        job.rows.resize(n * hidden_);
    }

    // Gate and up rows: the stored [gate; up] matrix's first and second `width` rows. One part
    // per expert, so a task holds the same rows of both halves and forms their BF16 middle - as
    // kernels::situ_rows stores it, quantized group by group exactly as a separate pass would -
    // while the rows it just wrote are still in its cache. Tasks start at whole 32-value groups
    // (the quantum), so no quantization group straddles two tasks; `width` is a multiple of 32.
    std::vector<RowPart> parts;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double one = ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()));
        parts.push_back({width_, 2 * one});
        cost += one;
    }
    const std::uint32_t threads      = work.pool ? work.pool->threads() : 1;
    const std::vector<float>& scales = gate_up_scales_.at(work.layer);
    // Six tasks per thread instead of three: this pool spans performance and efficiency
    // cores of about a third the speed, so finer claims shorten the slowest-worker's tail
    // (Sluice's 32-row chunk stealing; the gate phase's 32-row quantum already matches it).
    auto tasks = row_tasks(parts, threads, 32, 6);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part];
        const ops::GgufCpuMatrix gate_w{layer.gate_up, job.gate_up, layer.gate_up_row_bytes,
                                        width_, hidden_};
        const ops::GgufCpuMatrix up_w{
            layer.gate_up, job.gate_up + std::size_t(width_) * layer.gate_up_row_bytes,
            layer.gate_up_row_bytes, width_, hidden_};
        ops::gguf_cpu_rows(gate_w, job.input, task.begin, task.end, job.gate.data(), width_,
                           backend_);
        ops::gguf_cpu_rows(up_w, job.input, task.begin, task.end, job.up.data(), width_,
                           backend_);
        const float s = scales.empty() ? 1.0F : scales.at(std::size_t(job.expert));
        for (std::size_t j = 0; j < job.pairs.size(); ++j) {
            const std::size_t at = j * std::size_t(width_);
            for (int r = task.begin; r < task.end; ++r) {
                const float g = ops::silu_detail::mul(job.gate[at + r], s);
                const float u = ops::silu_detail::mul(job.up[at + r], s);
                job.middle_bf16[at + r] =
                    ops::gguf_cpu_detail::float_to_bf16(situ(g, u, gate_cap_, up_cap_));
            }
            job.middle.quantize_bf16(int(j), job.middle_bf16.data() + at, task.begin / 32,
                                     task.end / 32);
        }
    });
    const auto rows_done = work.pool ? work.pool->finished() : Clock::now();
    const auto middle    = Clock::now();
    const RowPart down{hidden_, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum, 6);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < count; ++i) {
            Job& job = jobs_[i];
            const ops::GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, hidden_, width_};
            ops::gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(), std::size_t(hidden_), backend_);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = weights[job.pairs[j]];
                const float* row   = job.rows.data() + j * hidden_;
                std::uint64_t* sum = sums + std::size_t(job.tokens[j]) * hidden_;
                // Two's complement: the GPU's unsigned atomic additions, modulo 2^64.
                for (int r = begin; r < end; ++r) {
                    sum[r] += static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const auto done = Clock::now();
    return {
        std::size_t(tokens) * hidden_ * 8,
        std::chrono::duration<double, std::micro>(rows_done - started + (done - middle)).count()};
}

} // namespace ninfer::models::inkling2

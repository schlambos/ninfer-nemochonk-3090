#include "models/mistral5/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/mxfp4_pal2.h"
#include "core/mxfp4_rans.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/model.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

// Rows per task are a multiple of 16: 64 bytes of FP32 outputs.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

void rows(const CpuRowsCall& call, ops::GgufCpuBackend backend);

// An NMR1 blob's rows, decoded one restart segment at a time into thread scratch: the
// window holds two segments (136 KiB, L2-resident) so a row straddling their boundary
// still reads one contiguous span, and the exact AVX2/scalar kernels run unchanged on
// each window's whole rows. No decoded byte ever round-trips through DDR.
void rows_rans(const CpuRowsCall& call, const std::uint8_t* stored,
               std::uint32_t stored_bytes, ops::GgufCpuBackend backend) {
    if (stored_bytes >= 4) {
        std::uint32_t magic = 0;
        std::memcpy(&magic, stored, 4);
        if (magic == kMxfp4RansV2Magic) {
            struct ScratchV2 {
                Mxfp4RansTables tables;
                Mxfp4RansV2Header header{};
                const std::uint8_t* key = nullptr;
                std::uint32_t key_bytes = 0;
                std::vector<std::uint8_t> window =
                    std::vector<std::uint8_t>(4 * kMxfp4SegmentBytesV2);
            };
            thread_local ScratchV2 sc;
            const auto parsed = mxfp4_rans_v2_header(stored, stored_bytes);
            if (!parsed) {
                throw std::runtime_error("Mistral 5 CPU experts: malformed NMR2 blob");
            }
            if (sc.key != stored || sc.key_bytes != stored_bytes ||
                std::memcmp(&sc.header, &*parsed, sizeof *parsed) != 0) {
                if (!sc.tables.build(*parsed)) {
                    throw std::runtime_error("Mistral 5 CPU experts: malformed NMR2 blob");
                }
                sc.header    = *parsed;
                sc.key       = stored;
                sc.key_bytes = stored_bytes;
            }
            const std::uint32_t bpr      = std::uint32_t(call.k / 32);
            const std::uint32_t segments = sc.header.blocks / kMxfp4RestartV2;
            std::uint8_t* window         = sc.window.data();
            for (int begin = call.begin; begin < call.end;) {
                const std::uint32_t seg0 =
                    std::uint32_t(begin) * bpr / kMxfp4RestartV2;
                const std::uint32_t count = std::min<std::uint32_t>(4u, segments - seg0);
                for (std::uint32_t s = 0; s < count; ++s) {
                    if (!sc.tables.decode_segment(stored, sc.header, seg0 + s,
                                                  window + std::size_t(s) * kMxfp4SegmentBytesV2)) {
                        throw std::runtime_error("Mistral 5 CPU experts: malformed NMR2 segment");
                    }
                }
                const std::uint32_t wfirst  = seg0 * kMxfp4RestartV2;
                const std::uint32_t wblocks = std::min(count * kMxfp4RestartV2,
                                                       sc.header.blocks - wfirst);
                int end = std::min(call.end, int((wfirst + wblocks) / bpr));
                end     = begin + (end - begin) / 8 * 8;
                if (end == begin) { end = call.end; }
                CpuRowsCall sub = call;
                sub.weights = window + (std::uint32_t(begin) * bpr - wfirst) * kMxfp4BlockBytes;
                sub.begin   = 0;
                sub.end     = end - begin;
                sub.pal2_bytes = 0;
                for (int c = 0; c < call.columns; ++c) { sub.out[c] = call.out[c] + begin; }
                rows(sub, backend);
                begin = end;
            }
            return;
        }
    }
    struct Scratch {
        Mxfp4RansTables tables;
        Mxfp4RansHeader header{};
        const std::uint8_t* key = nullptr;
        std::uint32_t key_bytes = 0;
        std::vector<std::uint8_t> window = std::vector<std::uint8_t>(2 * kMxfp4SegmentBytes);
    };
    thread_local Scratch scratch;
    const auto parsed = mxfp4_rans_header(stored, stored_bytes);
    if (!parsed) {
        throw std::runtime_error("Mistral 5 CPU experts: malformed NMR1 blob");
    }
    if (scratch.key != stored || scratch.key_bytes != stored_bytes ||
        std::memcmp(&scratch.header, &*parsed, sizeof *parsed) != 0) {
        if (!scratch.tables.build(*parsed)) {
            throw std::runtime_error("Mistral 5 CPU experts: malformed NMR1 blob");
        }
        scratch.header = *parsed;
        scratch.key = stored;
        scratch.key_bytes = stored_bytes;
    }
    const auto& header = scratch.header;
    const std::uint32_t blocks_per_row = std::uint32_t(call.k / 32);
    const std::uint32_t segments = header.blocks / kMxfp4Restart;
    std::uint8_t* window = scratch.window.data();
    const auto decode = [&](std::uint32_t segment, std::uint8_t* at) {
        if (!scratch.tables.decode_segment(stored, header, segment, at)) {
            throw std::runtime_error("Mistral 5 CPU experts: malformed NMR1 segment");
        }
    };
    std::uint32_t segment = std::uint32_t(call.begin) * blocks_per_row / kMxfp4Restart;
    decode(segment, window);
    bool second = segment + 1 < segments;
    if (second) { decode(segment + 1, window + kMxfp4SegmentBytes); }
    for (int begin = call.begin; begin < call.end;) {
        const std::uint32_t window_first = segment * kMxfp4Restart;
        const std::uint32_t window_blocks =
            std::min(kMxfp4Restart * (second ? 2 : 1), header.blocks - window_first);
        const std::uint32_t last_row = (window_first + window_blocks) / blocks_per_row;
        int end = std::min(call.end, int(last_row));
        end = begin + (end - begin) / 8 * 8;
        if (end == begin) { end = call.end; }
        CpuRowsCall sub = call;
        sub.weights = window + (std::uint32_t(begin) * blocks_per_row - window_first) *
                                    kMxfp4BlockBytes;
        sub.begin = 0;
        sub.end = end - begin;
        for (int c = 0; c < call.columns; ++c) { sub.out[c] = call.out[c] + begin; }
        rows(sub, backend);
        begin = end;
        if (begin >= call.end) { break; }
        ++segment;
        std::memmove(window, window + kMxfp4SegmentBytes, kMxfp4SegmentBytes);
        second = segment + 1 < segments;
        if (second) { decode(segment + 1, window + kMxfp4SegmentBytes); }
    }
}

void rows(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_rows_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_rows_avx2(call); }
#endif
    (void)backend;
    cpu_rows_scalar(call);
}

} // namespace

void cpu_rows_scalar(const CpuRowsCall& call) {
    if (call.pal2_bytes != 0) {
        if (call.pal2_bytes < 4) {
            throw std::runtime_error("PAL: invalid scalar blob size");
        }
        std::uint32_t magic = 0;
        std::memcpy(&magic, call.weights, 4);
        const std::uint32_t k_steps = std::uint32_t(call.k / 32);
        if (magic == kMxfp4Pal1Magic) {
            if (call.pal2_bytes < sizeof(Mxfp4Pal1Header)) {
                throw std::runtime_error("PAL1: invalid scalar blob size");
            }
            Mxfp4Pal1Header header{};
            std::memcpy(&header, call.weights, sizeof(header));
            const std::uint32_t blocks = mxfp4_pal1_blocks_from_stored(header, call.pal2_bytes);
            if (blocks == 0) { throw std::runtime_error("PAL1: corrupt scalar header"); }
            const bool raw_scales = (header.flags & kMxfp4Pal1FlagRaw) != 0;
            const std::uint8_t* nibbles =
                call.weights + mxfp4_pal1_nibble_offset(blocks, header.b1_bits, header.esc_count,
                                                        header.flags);
            const std::uint8_t* raw_sc  = raw_scales ? call.weights + kMxfp4Pal1HeaderBytes : nullptr;
            const std::uint8_t* b0      = raw_scales ? nullptr : call.weights + mxfp4_pal1_b0_offset(blocks);
            const std::uint8_t* b1      = raw_scales ? nullptr : call.weights + mxfp4_pal1_b1_offset(blocks);
            const std::uint8_t* escapes = raw_scales ? nullptr : call.weights + mxfp4_pal1_escape_offset(blocks, header.b1_bits);
            std::uint32_t start_r1 = 0, start_r2 = 0;
            if (!raw_scales) {
                mxfp4_pal1_prefix_ranks(call.weights, header, std::uint32_t(call.begin) * k_steps,
                                        start_r1, start_r2);
            }
            for (int c = 0; c < call.columns; ++c) {
                std::uint32_t r1 = start_r1, r2 = start_r2;
                for (int r = call.begin; r < call.end; ++r) {
                    const std::uint32_t row_blk = std::uint32_t(r) * k_steps;
                    const std::uint8_t* w = nibbles + std::int64_t(row_blk) * kMxfp4Pal2NibbleBytes;
                    float lane[32]        = {};
                    for (std::uint32_t s = 0; s < k_steps; ++s, w += kMxfp4Pal2NibbleBytes) {
                        const std::uint32_t blk = row_blk + s;
                        std::uint8_t exp        = header.palette[0];
                        if (raw_scales) {
                            exp = raw_sc[blk];
                        } else if ((b0[blk >> 3] >> (blk & 7u)) & 1u) {
                            if (r1 >= header.b1_bits) {
                                throw std::runtime_error("PAL1: scalar b1 overrun");
                            }
                            const bool is_esc = ((b1[r1 >> 3] >> (r1 & 7u)) & 1u) != 0u;
                            ++r1;
                            if (is_esc) {
                                if (r2 >= header.esc_count) {
                                    throw std::runtime_error("PAL1: scalar escape overrun");
                                }
                                exp = escapes[r2++];
                            } else {
                                exp = header.palette[1];
                            }
                        }
                        const float scale =
                            exp ? std::bit_cast<float>(std::uint32_t(exp) << 23) : 0x1p-127F;
                        for (int j = 0; j < 32; ++j) {
                            constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                                                           -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
                            const unsigned code = unsigned(w[j % 16]) >> (j / 16 * 4) & 15U;
                            lane[j] = std::fma(kValues[code] * scale, call.x[c][int(s) * 32 + j], lane[j]);
                        }
                    }
                    for (int n = 16; n; n /= 2) {
                        for (int j = 0; j < n; ++j) {
                            lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
                        }
                    }
                    const float sum = call.activate ? expert_relu2(lane[0]) : lane[0];
                    const auto bits = std::bit_cast<std::uint32_t>(sum);
                    call.out[c][r] =
                        std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
                }
            }
            return;
        }
        if (call.pal2_bytes < sizeof(Mxfp4Pal2Header)) {
            throw std::runtime_error("PAL2: invalid scalar blob size");
        }
        Mxfp4Pal2Header header{};
        std::memcpy(&header, call.weights, sizeof(header));
        const std::uint32_t blocks = mxfp4_pal2_blocks_from_stored(header, call.pal2_bytes);
        if (blocks == 0) { throw std::runtime_error("PAL2: corrupt scalar header"); }
        const bool raw_scales = (header.flags & kMxfp4Pal2FlagRaw) != 0;
        const std::uint8_t* nibbles =
            call.weights + mxfp4_pal2_nibble_offset(blocks, header.esc_count, header.flags);
        const std::uint8_t* raw_sc  = raw_scales ? call.weights + kMxfp4Pal2HeaderBytes : nullptr;
        const std::uint8_t* indices = raw_scales ? nullptr : call.weights + mxfp4_pal2_index_offset();
        const std::uint8_t* bitmap  = raw_scales ? nullptr : call.weights + mxfp4_pal2_bitmap_offset(blocks);
        const std::uint8_t* escapes = raw_scales ? nullptr : call.weights + mxfp4_pal2_escape_offset(blocks);
        const std::uint32_t start_esc =
            raw_scales ? 0 : mxfp4_pal2_prefix_escapes(bitmap, std::uint32_t(call.begin) * k_steps);
        for (int c = 0; c < call.columns; ++c) {
            std::uint32_t esc_pos = start_esc;
            for (int r = call.begin; r < call.end; ++r) {
                const std::uint32_t row_blk = std::uint32_t(r) * k_steps;
                const std::uint8_t* w = nibbles + std::int64_t(row_blk) * kMxfp4Pal2NibbleBytes;
                float lane[32]        = {};
                for (std::uint32_t s = 0; s < k_steps; ++s, w += kMxfp4Pal2NibbleBytes) {
                    const std::uint32_t blk = row_blk + s;
                    std::uint8_t exp = 0;
                    if (raw_scales) {
                        exp = raw_sc[blk];
                    } else if ((bitmap[blk >> 3] >> (blk & 7u)) & 1u) {
                        if (esc_pos >= header.esc_count) {
                            throw std::runtime_error("PAL2: scalar escape overrun");
                        }
                        exp = escapes[esc_pos++];
                    } else {
                        exp = header.palette[(indices[blk >> 2] >> (2u * (blk & 3u))) & 3u];
                    }
                    const float scale =
                        exp ? std::bit_cast<float>(std::uint32_t(exp) << 23) : 0x1p-127F;
                    for (int j = 0; j < 32; ++j) {
                        constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                                                       -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
                        const unsigned code = unsigned(w[j % 16]) >> (j / 16 * 4) & 15U;
                        lane[j] = std::fma(kValues[code] * scale, call.x[c][int(s) * 32 + j], lane[j]);
                    }
                }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
                    }
                }
                const float sum = call.activate ? expert_relu2(lane[0]) : lane[0];
                const auto bits = std::bit_cast<std::uint32_t>(sum);
                call.out[c][r] =
                    std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
            }
        }
        return;
    }
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; ++r) {
            const std::uint8_t* w = call.weights + r * stride;
            float lane[32]        = {};
            for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
                const float scale =
                    w[0] ? std::bit_cast<float>(std::uint32_t(w[0]) << 23) : 0x1p-127F;
                for (int j = 0; j < 32; ++j) {
                    constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                                                   -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
                    const unsigned code         = unsigned(w[1 + j % 16]) >> (j / 16 * 4) & 15U;
                    lane[j] = std::fma(kValues[code] * scale, call.x[c][at + j], lane[j]);
                }
            }
            for (int n = 16; n; n /= 2) {
                // 32 lanes fold on their halves first, then neighbour by neighbour.
                for (int j = 0; j < n; ++j) {
                    lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
                }
            }
            const float sum = call.activate ? expert_relu2(lane[0]) : lane[0];
            const auto bits = std::bit_cast<std::uint32_t>(sum);
            call.out[c][r] =
                std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
        }
    }
}

CpuExperts::CpuExperts(int latent, int width, int routes, ops::GgufCpuBackend backend)
    : latent_(latent), width_(width), routes_(routes),
      backend_(ops::gguf_cpu_backend_selected(backend)) {}

std::size_t CpuExperts::input_bytes(int latent, int tokens) {
    return std::size_t(tokens) * latent * 2;
}

std::size_t CpuExperts::product_bytes(int latent, int tokens, int routes) {
    return std::size_t(routes) * input_bytes(latent, tokens);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int pairs    = int(work.ids.size());
    if (pairs == 0 || pairs % routes_ != 0) {
        throw std::invalid_argument("Mistral 5 CPU experts: a call of whole tokens");
    }
    const int latent = latent_, width = width_;
    const auto* values = reinterpret_cast<const std::uint16_t*>(work.inputs);
    inputs_.resize(std::size_t(pairs / routes_) * latent);
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        inputs_[i] = std::bit_cast<float>(std::uint32_t(values[i]) << 16);
    }
    groups_.clear();
    std::size_t columns = 0;
    for (std::size_t i = 0; i < work.experts.size(); ++i) {
        if (work.blobs[i].size() < 2) {
            throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
        }
        bool open = false;
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != work.experts[i]) { continue; }
            if (!open || groups_.back().size == kCpuColumns) {
                const auto rans_of = [&](std::size_t b) {
                    return work.rans.size() == work.blobs.size() &&
                                   work.rans[i].size() > b
                               ? work.rans[i][b]
                               : 0;
                };
                const auto pal2_of = [&](std::size_t b) {
                    return work.pal2.size() == work.blobs.size() &&
                                   work.pal2[i].size() > b
                               ? work.pal2[i][b]
                               : 0;
                };
                groups_.push_back({reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]),
                                   reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]),
                                   rans_of(0),
                                   rans_of(1),
                                   pal2_of(0),
                                   pal2_of(1),
                                   {},
                                   0,
                                   columns});
                open = true;
            }
            groups_.back().pairs[groups_.back().size++] = p;
            ++columns;
        }
    }
    middle_.resize(columns * width);
    rows_.resize(columns * latent);
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    const auto phase            = [&](bool up) {
        const int k = up ? latent : width, n = up ? width : latent;
        const auto execute = [&](RowTask task) {
            const Group& g      = groups_[task.part];
            CpuRowsCall call;
            call.weights  = up ? g.up : g.down;
            call.k        = k;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = g.size;
            call.activate   = up;
            call.pal2_bytes = up ? g.up_pal2 : g.down_pal2;
            for (int c = 0; c < g.size; ++c) {
                call.x[c]   = up ? inputs_.data() + std::size_t(g.pairs[c] / routes_) * latent
                                            : middle_.data() + (g.at + c) * width;
                call.out[c] = (up ? middle_.data() : rows_.data()) + (g.at + c) * n;
            }
            if (const std::uint32_t stored = up ? g.up_rans : g.down_rans) {
                rows_rans(call, up ? g.up : g.down, stored, backend_);
            } else {
                rows(call, backend_);
            }
            if (up) { return; }
            for (int c = 0; c < g.size; ++c) {
                auto* to = reinterpret_cast<std::uint16_t*>(work.products) +
                           std::size_t(g.pairs[c]) * latent;
                for (int r = task.begin; r < task.end; ++r) {
                    to[r] = std::uint16_t(std::bit_cast<std::uint32_t>(call.out[c][r]) >> 16);
                }
            }
        };
        // A rans group runs as one task: its segment window then decodes each segment
        // once, where row cuts would decode the boundary segments again per cut. Groups
        // still parallelize across the pool.
        const bool rans_phase = std::any_of(groups_.begin(), groups_.end(),
                                            [&](const Group& g) {
                                                return up ? g.up_rans : g.down_rans;
                                            });
        if (rans_phase) {
            return run(work.pool, groups_.size(), [&](std::size_t index) {
                execute({std::uint32_t(index), 0, n});
            });
        }
        // At decode each selected expert costs the same. Divide all their rows together so
        // a worker can finish one expert and start the next in the same task.
        // On AVX-512, Flash's larger expert sets run faster with several tasks per worker.
        const bool large_flash = backend_ == ops::GgufCpuBackend::Avx512Vnni &&
                                 latent_ == 1536 && columns >= (threads == 12 ? 6 : 7);
        if (!large_flash && pairs == routes_ && columns == groups_.size() &&
            (threads == 12 || threads == 16)) {
            const std::size_t units = columns * (n / kRowQuantum);
            const auto tasks = std::min<std::size_t>(threads, units);
            run(work.pool, tasks, [&](std::size_t i) {
                auto at = (i * units / tasks) * kRowQuantum;
                const auto end = ((i + 1) * units / tasks) * kRowQuantum;
                while (at < end) {
                    const auto group = at / n;
                    const auto stop  = std::min(end, (group + 1) * n);
                    execute({std::uint32_t(group), int(at % n), int(stop - group * n)});
                    at = stop;
                }
            });
            return;
        }
        // For other decode shapes every part has one column and identical cost. Partition
        // equal parts directly instead of allocating two vectors and fitting costs twice.
        if (pairs == routes_ && !groups_.empty()) {
            const auto count = std::uint32_t(groups_.size());
            const int units = n / kRowQuantum;
            const int cuts = std::clamp(int((3 * threads + count / 2) / count), 1, units);
            return run(work.pool, count * cuts, [&](std::size_t index) {
                const int i = int(index) % cuts;
                execute({std::uint32_t(index / cuts), (units * i / cuts) * kRowQuantum,
                         (units * (i + 1) / cuts) * kRowQuantum});
            });
        }
        std::vector<RowPart> parts;
        for (const Group& g : groups_) { parts.push_back({n, ExpertSplit::cpu_work(1.0, g.size)}); }
        const auto tasks = row_tasks(parts, threads, kRowQuantum);
        run(work.pool, tasks.size(), [&](std::size_t index) { execute(tasks[index]); });
    };
    phase(true);
    phase(false);
    const auto done = work.pool ? work.pool->finished() : Clock::now();
    return {product_bytes(latent, pairs / routes_, routes_),
            std::chrono::duration<double, std::micro>(done - started).count()};
}

} // namespace ninfer::models::mistral5

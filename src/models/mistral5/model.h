#pragma once

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "models/mistral5/embedding_rows.h"
#include "core/weight.h"
#include "models/mistral5/weights.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/frontend/resources.h"
#include "ninfer/model_enums.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5 {

struct Model {
    artifact::MaterializedArtifact backing;
    qwen3_5::FrontendResources frontend;
    qwen3_5::InstanceInfo identity;
    ExpertResidency placement{};
    std::vector<std::filesystem::path> files;
    Weight embedding{}, readout{}, norm{};
    std::unique_ptr<EmbeddingRows> rows;
    std::unique_ptr<HostMemoryRegistration> row_pin;
    Matrix head{};
    // Flash's geometry (weights.h), Nano's otherwise.
    bool flash = false;
    bool coded = false; // some matrix is encoded (Matrix::encoded)
    // Values of the largest encoded matrix but the head, which a wide call decodes whole.
    std::int64_t coded_values = 0;

    struct Vision {
        struct Block {
            Matrix q{}, k{}, v{}, out{}, gate{}, up{}, down{};
            Weight attention_norm{}, ffn_norm{};
        };

        Matrix patch{}, merge{}, input{}, output{};
        Weight pre{}, norm{};
        Block blocks[30]{};
        // --vision-residency overlay: the blocks' matrices stay in pinned host memory and pass
        // through two device slots as the tower runs; their norms and the other matrices stay on
        // the device.
        bool streamed = false;
    };

    std::optional<Vision> vision;

    struct Drafter {
        Layer layer;
        Weight norm_e{}, norm_h{}, norm{};
        Matrix linear{};
        // The artifact's draft head (proposal/head, every vocabulary row); without it the drafts
        // take the target's head.
        std::optional<ninfer::Weight> head;
    };

    std::optional<Drafter> mtp;
    std::vector<Layer> layers;
    std::vector<ExpertBanks> banks;
    std::unique_ptr<FxsHostPool> fxs_host;
    bool expert_pal1 = false;
    // The --dense-bits matrices' device buffers (codes, then their scales).
    std::vector<DeviceBuffer> dense_storage;
    int recurrent = 0, attention = 0, routed = 0;

    // Expert parallelism with the routed experts on the devices: rank r holds owners[bank][r] of
    // every MoE layer (ascending IDs), pieces[r][bank] their rows expert after expert; rank 0's
    // are also the layers' own w1 and w2. Rank r's experts take the routes [ends[r], ends[r + 1])
    // of the placement order: each rank's experts in turn.
    struct Piece {
        Weight w1{}, w2{};
    };

    ExpertOwners owners;
    std::vector<std::uint64_t> ends;
    std::vector<std::vector<Piece>> pieces;

    int hidden() const { return flash ? Flash::hidden : Nano::hidden; }

    std::string_view pattern() const { return flash ? Flash::pattern : Nano::pattern; }

    const auto& resources() const { return frontend; }

    const auto& info() const { return identity; }

    const auto& storage_stats() const { return backing.stats(); }

    ExpertResidency expert_residency() const { return placement; }
};

bool is_mistral5(const artifact::Reader& reader);
inline constexpr std::uint32_t prompt_span_chunks = 5;
// Ultra-wide prompt span target (Rank 2): reserve GrowableRegion VA for up to 54 chunks
// (110,592 tokens, 2-span ~108K for 215K prompts, 1-span for <=64K; 0 B physical VRAM at rest).
// Overridable via NINFER_MAX_SPAN_CHUNKS within [prompt_span_chunks, prompt_span_max_chunks_cap].
inline constexpr std::uint32_t prompt_span_wide_chunks    = 54;
inline constexpr std::uint32_t prompt_span_max_chunks_cap = 128;
// Encoded values of one layer, and the physical span tail a five-chunk candidate would lend to
// the elastic expert cache (0 when the candidate is below the 200 MiB / 60-slot gate).
std::int64_t decoded_layer_values(const Model& model);
std::uint64_t prompt_span_reclaim(const Model& model, std::uint32_t prefill_chunk,
                                  std::uint32_t max_context, std::uint64_t expert_slot,
                                  int device);
// Whether borrowing `borrow` bytes of prompt-span workspace fits beside the locked experts: the
// elastic cache can give up cache_bytes - locked_bytes, the device free_bytes - keep_bytes, and
// idle fixed-VA buffers can lend `loanable_bytes` for the span's duration (restored on return).
// Backed KV is not charged again here: growing it already shrank the cache (back()), and the
// fixed state counted in kv_backed never came out of the cache.
inline bool prompt_span_borrow_fits(std::uint64_t borrow, std::uint64_t cache_bytes,
                                    std::uint64_t locked_bytes, std::uint64_t free_bytes,
                                    std::uint64_t keep_bytes, std::uint64_t loanable_bytes = 0) {
    const std::uint64_t shrinkable = cache_bytes > locked_bytes ? cache_bytes - locked_bytes : 0;
    const std::uint64_t headroom =
        shrinkable + (free_bytes > keep_bytes ? free_bytes - keep_bytes : 0) + loanable_bytes;
    return borrow <= headroom;
}
// Physical bytes needed from idle fixed-VA buffers when shrinkable cache and free headroom alone
// do not cover `borrow` (0 when no temporary loan is needed).
inline std::uint64_t prompt_span_loan_needed(std::uint64_t borrow, std::uint64_t cache_bytes,
                                             std::uint64_t locked_bytes,
                                             std::uint64_t free_bytes,
                                             std::uint64_t keep_bytes) {
    const std::uint64_t shrinkable = cache_bytes > locked_bytes ? cache_bytes - locked_bytes : 0;
    const std::uint64_t covered =
        shrinkable + (free_bytes > keep_bytes ? free_bytes - keep_bytes : 0);
    return borrow > covered ? borrow - covered : 0;
}
std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                            const std::filesystem::path& routing_profile,
                            std::optional<std::uint64_t> expert_cache_bytes,
                            std::uint32_t max_context, std::uint32_t prefill_chunk,
                            int dense_bits, bool head_q6, bool mtp, bool draft_head, bool vision,
                            bool host_embedding, std::uint32_t lookup_tokens,
                            bool expert_rans, const std::filesystem::path& rans_cache,
                            DeviceContext& device,
                            const StartupObserver* observer,
                            bool expert_pal2 = false,
                            const std::filesystem::path& nmr2_cache = {},
                            bool expert_pal1 = false,
                            bool expert_fxs = false,
                            const artifact::MaterializeOptions* materialize_options = nullptr,
                            bool stream_vision = false,
                            std::span<const double> expert_split = {},
                            const ExpertRouteCounts& expert_counts = {});
std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement,
                            const artifact::MaterializeOptions& materialize, bool mtp,
                            bool draft_head, bool vision, bool stream_vision, bool host_embedding,
                            DeviceContext& device,
                            const StartupObserver* observer,
                            std::span<const double> expert_split = {},
                            const ExpertRouteCounts& expert_counts = {});

} // namespace ninfer::models::mistral5

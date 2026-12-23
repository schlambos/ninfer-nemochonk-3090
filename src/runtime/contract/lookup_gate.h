#pragma once

// The per-request miss-cost gate for context-lookup rounds (lookup_draft.h). A lookup
// round verifies d drafted tokens at once; on a box whose experts live off the device,
// the draft rows route experts a plain step would not, and a round whose drafts mostly
// die can cost more in expert misses than its tokens save. The gate prices that from
// measurements alone: G = (1 + a) * plain_s - round_s, the seconds its committed tokens
// would have taken plain (a = accepted drafts a round, EMAs of this request's own
// rounds) less the round's measured seconds. Before the first round, the caller predicts
// round_s from its delivery miss counters (plain misses a token priced by the tier's
// live file/RAM cost ratio) and a prior acceptance, so a request on a cold cache starts
// closed instead of learning the hard way.
//
// State is per request: one conversation whose text never repeats must not shut lookup
// off for the next, and a closed gate reprobes at two drafts every 64 closed steps so a
// changed conversation (or a warmed cache) can reopen it. Verification is untouched by
// all of this -- the gate only decides whether to propose, never what to accept.

#include <algorithm>
#include <cstdint>

namespace ninfer::runtime {

struct LookupGate {
    static constexpr std::uint64_t kReprobeInterval = 96;

    bool open                  = true;
    double accepted            = 0; // EMA of accepted drafts a round
    double round_seconds       = 0; // EMA of a lookup round step's seconds
    double last_accepted       = 0; // most recent round's accepted drafts
    double last_round_seconds  = 0; // most recent round's measured seconds
    std::uint64_t rounds       = 0;
    std::uint64_t priced_rounds = 0;
    std::uint64_t closed_steps = 0;
    std::uint32_t bad_streak   = 0;

    static double ema(double current, double sample) {
        return current == 0 ? sample : current + (sample - current) / 4;
    }

    static double ema_plain(double current, double sample) {
        return current == 0 ? sample : current + (sample - current) / 8;
    }

    // The drafts a round may take now: the full width while open, a two-draft reprobe
    // every kReprobeInterval closed steps, else none.
    [[nodiscard]] std::uint32_t width(std::uint32_t widest) const {
        if (open) { return widest; }
        return closed_steps % kReprobeInterval == 0 ? std::min(widest, 2u) : 0;
    }

    void observe_round(double accepted_drafts, double seconds) {
        accepted           = ema(accepted, accepted_drafts);
        round_seconds      = ema(round_seconds, seconds);
        last_accepted      = accepted_drafts;
        last_round_seconds = seconds;
        ++rounds;
        // A reprobe round while closed consumes this reprobe slot; wait a full interval before
        // reprobing again if it fails to reopen the gate.
        if (!open) { closed_steps = 1; }
    }

    void observe_closed() { ++closed_steps; }

    // Seconds a round saves. The predicted terms stand in only until a round of this
    // request has been measured.
    [[nodiscard]] double gain(double plain_seconds, double predicted_round,
                              double predicted_accepted) const {
        const double kept  = rounds ? accepted : predicted_accepted;
        const double round = rounds ? round_seconds : predicted_round;
        return (1 + kept) * plain_seconds - round;
    }

    // Reprices the gate; true when it flipped. Staying open requires a small positive
    // margin and no 2-round streak of net-losing rounds (so a single lucky reprobe cannot
    // burn 15 slow low-acceptance rounds before the EMA catches up); reopening requires a
    // quarter token of margin and a non-losing latest round.
    bool reprice(double plain_seconds, double predicted_round, double predicted_accepted) {
        if (rounds != priced_rounds) {
            priced_rounds       = rounds;
            const double single = (1.0 + last_accepted) * plain_seconds - last_round_seconds;
            bad_streak          = single <= 0.0 ? (bad_streak + 1u) : 0u;
        }
        const double g  = gain(plain_seconds, predicted_round, predicted_accepted);
        const bool next = open ? (g > 0.10 * plain_seconds && bad_streak < 2u)
                               : (g > 0.25 * plain_seconds && bad_streak == 0u);
        if (next == open) { return false; }
        open = next;
        // A gate closed before any round ran keeps closed_steps == 0 so one 2-draft probe can
        // measure the request; closing after measured losing rounds waits a full interval.
        closed_steps = open ? 0 : (rounds != 0 ? 1 : 0);
        return true;
    }
};

} // namespace ninfer::runtime

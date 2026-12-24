#include "runtime/contract/lookup_gate.h"

#include <cstdio>

using ninfer::runtime::LookupGate;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}
} // namespace

int main() {
    constexpr double kPlain = 13e-3; // seconds a token, synthetic decode pace
    // A fresh gate is open at full width.
    LookupGate gate;
    expect(gate.open && gate.width(7) == 7 && gate.width(3) == 3, "fresh gate open");
    // Pre-first-round prediction: a huge predicted round closes it before any round ran,
    // and the first closed step already reprobes at two drafts; a failed reprobe then waits
    // a full interval before reprobing again.
    LookupGate predicted;
    expect(predicted.reprice(kPlain, 10 * kPlain, 3.5) && !predicted.open,
           "prediction closes pre-first-round");
    expect(predicted.width(7) == 2, "closed gate reprobes at two drafts");
    predicted.observe_round(0, 2 * kPlain);
    expect(!predicted.reprice(kPlain, 10 * kPlain, 3.5) && !predicted.open,
           "failed reprobe keeps gate closed");
    expect(predicted.width(7) == 0, "failed reprobe consumes reprobe slot");
    // Good rounds keep it open: 6 accepted of 7 in 1.6 plain steps is a clear win.
    for (int i = 0; i < 16; ++i) { gate.observe_round(6, 1.6 * kPlain); }
    expect(!gate.reprice(kPlain, 0, 0) && gate.open, "good rounds stay open");
    expect(gate.gain(kPlain, 0, 0) > 4 * kPlain, "gain is the saved plain time");
    // Bad rounds close it: nothing accepted and the round takes two plain steps.
    LookupGate bad;
    for (int i = 0; i < 16; ++i) { bad.observe_round(0, 2 * kPlain); }
    expect(bad.reprice(kPlain, 0, 0) && !bad.open, "bad rounds close the gate");
    // After measured losing rounds, the gate waits a full kReprobeInterval before reprobing.
    expect(bad.width(7) == 0, "closed immediately after losing rounds");
    for (std::uint64_t i = 0; i < LookupGate::kReprobeInterval - 1; ++i) { bad.observe_closed(); }
    expect(bad.width(7) == 2, "reprobe every kReprobeInterval closed steps");
    expect(bad.width(1) == 1, "reprobe respects narrower widest");
    // A good reprobe round reopens it and resets the closed-step cadence.
    for (int i = 0; i < 12; ++i) {
        bad.observe_round(2, 1.2 * kPlain);
        (void)bad.reprice(kPlain, 0, 0);
    }
    expect(bad.open && bad.closed_steps == 0, "good reprobe reopens");
    expect(bad.width(7) == 7, "reopened at full width");
    // Two consecutive net-losing rounds close an open gate even after a lucky initial reprobe.
    LookupGate lucky;
    lucky.observe_round(2, 1.5 * kPlain);
    expect(!lucky.reprice(kPlain, 0, 0) && lucky.open, "lucky first round stays open");
    lucky.observe_round(0, 2.5 * kPlain);
    expect(!lucky.reprice(kPlain, 0, 0) && lucky.open, "one bad round tolerates noise");
    lucky.observe_round(0, 2.5 * kPlain);
    expect(lucky.reprice(kPlain, 0, 0) && !lucky.open, "two consecutive bad rounds close gate");
    // The measured round replaces the prediction terms once rounds exist.
    LookupGate measured;
    measured.observe_round(7, kPlain);
    expect(measured.gain(kPlain, 1000.0, 0.0) == 7 * kPlain,
           "measured gain ignores prediction");
    std::printf("lookup gate: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

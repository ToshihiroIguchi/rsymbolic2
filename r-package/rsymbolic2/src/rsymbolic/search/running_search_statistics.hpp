// SPDX-License-Identifier: Apache-2.0
// Part of rsymbolic2, Copyright 2026 Toshihiro Iguchi.
// Defaults and search/mutation mechanisms are matched to SymbolicRegression.jl /
// PySR (Apache-2.0, (C) Miles Cranmer); see the NOTICE file for attribution.

#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace rsymbolic {
namespace detail {

// Running histogram of complexity (node count) for PySR-style frequency-based adaptive
// parsimony: SR.jl RunningSearchStatistics (AdaptiveParsimony.jl). Every bin starts at
// 1.0. Tournament selection multiplies a member's cost by
// exp(scaling * normalized[complexity]), and the use_frequency acceptance test compares
// the normalized frequencies of the parent's and the child's complexity.
//
// There is ONE instance per run, shared by all populations (SR.jl keeps one per output).
// The search updates it only at the serial point after each epoch (see run_evolution), so
// during the parallel region it is read-only.
struct RunningSearchStatistics {
    std::vector<double> frequencies;   // index 0 unused (0.0); bins [1, maxsize] are tracked
    std::vector<double> normalized;    // snapshot taken by the last normalize()
    int                 maxsize     = 1;
    int                 window_size = 100000;

    // SR.jl sizes the histogram exactly by `maxsize` (= max_nodes): one bin per
    // complexity 1..maxsize, so the uniform baseline is 1/maxsize. This is what makes
    // PySR's adaptive_parsimony_scaling = 1040 transfer exactly (docs/28 §B1). Bin 0 is
    // kept only for 1-based indexing.
    void init(int max_nodes, int window) {
        maxsize = std::max(1, max_nodes);
        frequencies.assign(static_cast<std::size_t>(maxsize) + 1, 1.0);
        frequencies[0] = 0.0;
        normalized.assign(frequencies.size(), 0.0);
        window_size = std::max(1, window);
        normalize();
    }

    bool in_range(int complexity) const {
        return complexity >= 1 && complexity <= maxsize;
    }

    // SR.jl update_frequencies!: count one member. Complexities outside [1, maxsize] are
    // not tracked.
    void update(int complexity) {
        if (!in_range(complexity)) return;
        frequencies[static_cast<std::size_t>(complexity)] += 1.0;
    }

    double total() const {
        double s = 0.0;
        for (const double f : frequencies) s += f;
        return s;
    }

    // SR.jl move_window!: while the histogram sums to more than window_size, subtract the
    // same amount from every bin that is above 1, never taking a bin below 1. The loop
    // guards (1000 iterations, a subtraction below 1e-6) are SR.jl's.
    void move_window() {
        constexpr double kSmallestFrequency = 1.0;
        constexpr int    kMaxLoops          = 1000;
        const double current = total();
        if (!(current > static_cast<double>(window_size))) return;
        double difference = current - static_cast<double>(window_size);
        int num_loops = 0;
        while (difference > 0.0) {
            std::size_t num_remaining = 0;
            double      smallest      = 0.0;
            for (std::size_t c = 1; c < frequencies.size(); ++c) {
                const double f = frequencies[c];
                if (f > kSmallestFrequency) {
                    if (num_remaining == 0 || f < smallest) smallest = f;
                    ++num_remaining;
                }
            }
            // Every bin is already at the floor (window_size < maxsize).
            if (num_remaining == 0) break;
            const double amount =
                std::min(difference / static_cast<double>(num_remaining),
                         smallest - kSmallestFrequency);
            for (std::size_t c = 1; c < frequencies.size(); ++c)
                if (frequencies[c] > kSmallestFrequency) frequencies[c] -= amount;
            const double subtracted = amount * static_cast<double>(num_remaining);
            difference -= subtracted;
            ++num_loops;
            if (num_loops > kMaxLoops || subtracted < 1e-6) break;
        }
    }

    // SR.jl normalize_frequencies!.
    void normalize() {
        const double sum = total();
        if (sum <= 0.0) return;
        for (std::size_t i = 0; i < frequencies.size(); ++i)
            normalized[i] = frequencies[i] / sum;
    }

    // Normalised frequency of `complexity`; 0 outside [1, maxsize] so no penalty applies
    // there, exactly as SR.jl's _best_of_sample guards the lookup (docs/28 §B1).
    double freq_at(int complexity) const {
        if (!in_range(complexity)) return 0.0;
        return normalized[static_cast<std::size_t>(complexity)];
    }

    // Frequency used by the use_frequency mutation-acceptance test (SR.jl next_generation):
    // the normalized frequency in range, else 1e-6 (NOT 0) so an out-of-range complexity
    // never makes the old/new ratio divide by zero.
    double freq_for_accept(int complexity) const {
        if (!in_range(complexity)) return 1e-6;
        const double f = normalized[static_cast<std::size_t>(complexity)];
        return f > 0.0 ? f : 1e-6;
    }
};

}  // namespace detail
}  // namespace rsymbolic

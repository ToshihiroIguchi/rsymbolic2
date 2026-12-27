# 93. Scratch-pool bounds fix and four search-parity fixes

Date: 2026-12-27. Reference: SymbolicRegression.jl 1.11.0 (line numbers below).

Fix 1 is behaviour-neutral. Fixes 2-5 change the default search trajectory by design: each
brings a mechanism into line with SR.jl (CLAUDE.md "PySR Default Parity").

## 1. Out-of-bounds optimiser scratch

`run_evolution` sized the per-worker scratch pool by `omp_get_max_threads()`, while the team
is `resolve_team_size(n_islands, n_threads, ...)`, which is larger when the caller passes
`n_threads > omp_get_max_threads()` (e.g. `OMP_NUM_THREADS=2`, `n_threads=8`). Workers then
indexed past the end of the pool. The team size is now resolved once and used for the pool and
for both parallel regions. The search digest (`diag_search_digest`) was byte-identical before
and after this fix alone.

## 2. Tournament sampling without replacement

`Population.jl:104` samples `tournament_selection_n` members with `replace=false`.
rsymbolic2 drew with replacement. It now takes `min(k, population_size)` distinct members by a
partial Fisher-Yates shuffle over an island-owned index buffer
(`detail::sample_without_replacement`).

## 3. Birth stamp after constant optimisation

`ConstantOptimization.jl:87-93` sets `member.birth` when `result.minimum < baseline`, so an
improved member is the youngest for regularised evolution. `detail::fit_constants` reports
whether the constants changed (the optimiser is monotone from the starting point, so they
change exactly when it improved), and `optimize_and_simplify_population` re-stamps the member
in member order.

## 4. Non-finite children

In SR.jl an incomplete evaluation returns loss `Inf`, and `next_generation` rejects only
`isnan(after_cost)` (`Mutate.jl:260`); crossover children (`Mutate.jl:672-700`) are not
tested at all. An `Inf` child therefore enters the population. rsymbolic2 now rejects only
NaN. Consequences handled:

- **Sentinel loss.** The optimiser clamps a non-finite residual to 1e10, so an invalid tree
  could come back with a finite loss of about 1e20 or more. `fit_constants` re-measures any
  loss at or above 1e20 by a real forward pass (charged to the evaluation counters) and keeps
  the constants only if that is finite. This was already reachable through invalid initial
  members.
- **Population pass.** A member that was already `Inf` adopts the simplified tree with loss
  `Inf`; a finite member is never replaced by a non-finite result.
- **Batching.** `finalize_costs_and_merge` writes `Inf` for a non-finite full-data loss
  instead of keeping the batch loss, and does not archive it.
- **Reporting.** The Pareto front only admits losses strictly below `+Inf`. Infinite costs are
  never divided (`Inf/Inf`), so cost ordering stays a strict weak order.

If every candidate of a run were invalid, the Pareto front would be empty (as was already
possible before, through the initial population).

## 5. One frequency histogram per run

SR.jl keeps one `RunningSearchStatistics` per output, shared by all populations. Each
iteration it counts every member of the population after `optimize_and_simplify_population`
and before migration (`SymbolicRegression.jl:908`), moves the window (`:983`), and each
population iteration normalises its own copy once at its start (`:1113`); that copy is taken
before the window moves. Initial populations are not counted.

rsymbolic2 previously kept one histogram per island, updated per accepted child and per
initial member and renormalised every generation. It now keeps one in `run_evolution`, passed
read-only to the islands. After each epoch (`migration_interval` generations, one PySR
iteration) and before migration it counts all members in island order, normalises, then moves
the window. `move_window` is a port of `move_window!` (`AdaptiveParsimony.jl:55`) and replaces
the earlier proportional scaling.

Residual difference: rsymbolic2 does this at one synchronous epoch boundary for all
populations, where SR.jl does it population by population as each one finishes.

## Tests

`standalone/tests/test_search_parity.cpp`: distinct sampling, full-sample tournament, window
decay, `fit_constants`, reported losses equal to an independent recomputation on log/sqrt
problems over negative inputs (including progress snapshots and batching), and identical
results for `n_threads` 1, 3 and 8 with `omp_get_max_threads() == 2`.

The fixed-seed expression guard in `test_evolutionary_search.cpp` was updated. It now has one
string per standard library: `std::uniform_int_distribution` is implementation-defined, so
MSVC and libstdc++ follow different trajectories from the same seed.

## Benchmark evidence

Paired comparison, 2026-12-27: commit `c4c8836` (before) against this change (after, all of
fixes 1-5), on the 25 Feynman dev-gate problems with seeds 1-5 and the gate's frozen
parameters (`benchmarks/02_feynman_gate.R`, 2800 generations). Windows 11, 12 logical cores,
R 4.6.0 / Rtools 45. Unlike the gate, each run used one thread with ten runs in parallel, and
the time limit was 900 s; no run reached it (maximum 702 s), so every run was bounded by
generations or by the early stop, not by the clock. Median cpu/wall was 0.88 before and 0.91
after (minimum 0.40 and 0.38), so the machine was not starved overall.

| | before | after |
|---|---|---|
| runs recovered (NMSE < 1e-4) | 96/125 | 104/125 |
| problems recovered in a majority of seeds | 19/25 | 21/25 |
| total evaluations | 200.9 M | 188.0 M |
| total CPU time | 14492 s | 14722 s |

By (problem, seed) pair, 13 runs were gained and 5 lost (two-sided sign test p = 0.096). That
is evidence against a regression, and only suggestive of an improvement. Problems whose count
changed: harmonic_ke 0 to 3, interference 0 to 2, lorentz_x 3 to 4, center_mass 4 to 5,
boltzmann_dist 2 to 3. None went down. Recovery is judged by NMSE alone, so a recovered run is
not necessarily the true structure (`docs/44`). The fixes were not measured separately.

**Speed.** CPU time per evaluation rose from 72 to 78 us over these runs, while evaluations
fell, so the total is about 1.6% higher. The time of a small run depends on the trajectory: the
`benchmark_quick` test without OpenMP went from a median of
5.4 s to 7.5 s (five alternating runs), whereas a 12-seed probe of a
similar exponential problem with 400 members and 31 islands went from a median of 2.07 s to
1.51 s, and with one island from 0.075 s to 0.090 s. The ctest hang limit of `benchmark_quick`
was raised from 30 s to 120 s, because on
a machine busy with other builds it took 28 s before and over 30 s after.

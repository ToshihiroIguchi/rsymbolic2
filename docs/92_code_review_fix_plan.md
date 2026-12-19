# 92 — Whole-codebase review (2026-12-17): findings and fix plan

Five read-only reviews (search core, expression/optimizer core, R package, Python package +
CI, web GUI + WASM bridge) were run against `master` at `63f5502`. Each finding below was
re-checked against the code; the PySR-parity ones were checked against the installed
SymbolicRegression.jl 1.11.0 source (`~/.julia/packages/SymbolicRegression/3nKj1/src`).
Items already recorded as decisions in `docs/90` §1, `docs/73`, `docs/74`, `docs/75` were not
re-reported.

Nothing found is a crash or memory-safety defect on valid input. The findings are PySR
default-parity divergences, input-validation gaps, and documentation that contradicts code.

## 1. Findings

### A. PySR default-parity divergences in the search (CLAUDE.md: a divergence is a bug)

| id | finding | SR.jl evidence | default trajectory changes? |
|---|---|---|---|
| C1 | Migrants keep their old `birth` stamp (`inject_migrants`, `evolutionary_search.cpp` ~1172), so `oldest_index` treats HoF/foreign migrants as arbitrarily old or young. The `hall_of_fame.hpp` comment says birth is "ignored by migration", which is false. | `Migration.jl:34` `reset_birth!` on every migrant | yes |
| C2 | The adaptive-parsimony exponent is clamped at 50 (`adjusted_cost`), which at scaling 1040 binds once one size holds > ~4.8% of the mass and flattens the penalty across all over-represented sizes. `docs/28` §B1 already notes SR.jl clamps nothing. | `Population.jl:139` `cost * exp(scaling * frequency)` with no clamp | yes |
| C3 | `max_depth` is not enforced by mutation or crossover (only by `generate_random_tree`). | `CheckConstraints.jl:90`, called from `Mutate.jl:229,657-658` | no at default (depth ≤ size when `maxdepth = maxsize`) |
| C4 | A mutation that fails its constraint is tried once; SR.jl retries the same sampled mutation up to 10 times before skipping. | `Mutate.jl:188-236` (`max_attempts = 10`) | only on the failure path |
| C5 | `target_loss = 1e-10` is a default early stop in C++, R and Python. PySR's `early_stop_condition` default is `None`: no early stop. Not recorded as a decision in `docs/28`/`29`/`90`. | `sr.py` default | yes (run length on exactly-solvable problems) — **decided: keep**, see §3 |

### B. Correctness outside the parity table

| id | finding |
|---|---|
| D1 | `pow` derivative is 0 for `x <= 0` in all three AD paths (`dual.hpp`, `multi_dual.hpp`, `soa_eval.hpp`), including negative base with integer exponent where the value is finite. LM then sees a zero gradient, e.g. `(x0 - c)^2` with `c` above every `x0` never moves. `docs/69` §8 recorded this as "not changed, not measured"; the reasoning assumed only NaN-valued cases were affected. |
| D2 | `seed = 0` is documented (R, Python) as non-deterministic but the core seeds island 0 with 0 deterministically; nothing anywhere draws entropy. PySR's default `random_state=None` is non-deterministic. |
| D3 | `seed` reaches `static_cast<uint64_t>(double)` unvalidated in R, Python and WASM: negative, NaN or ≥ 2^64 is undefined behaviour. |
| D4 | Unit parser: `std::stoi` throws `out_of_range` (not `invalid_argument`) on a huge exponent; `pow_rational` wraps `int32` silently on `m^100000`. |

### C. Binding-layer input handling

| id | layer | finding |
|---|---|---|
| R1 | R | Formula interface silently drops NA rows (`model.frame` default `na.omit`) at fit and in `predict`, contradicting `docs/81` (no silent row drop; `predict` propagates NA). |
| R2 | R | Formula path rejects logical predictors the matrix path accepts (`docs/80` accepts them). |
| R3 | R | `NA`/out-of-range numeric options (`crossover_probability = NA`, `optimize_probability = 5`, `timeout_seconds = NA`, `simplify = NA`) are passed through silently. |
| R4 | R | Character `y` is silently coerced with `as.numeric`. |
| P1 | Python | A wrong-length `variable_names` is rejected only after the whole search has run. |
| P2 | Python | A failed `fit` leaves the previous `result_` answering `predict`/`score`. |
| P3 | Python | `predict` before `fit` raises plain `RuntimeError`, not something `NotFittedError`-compatible. |
| W1 | web | Worker `onmessage` does not check that the sender is the current worker; a message queued from a terminated worker can be committed against a new run (very low likelihood, same symptom as `e095231`). |
| W2 | WASM | `get_int` has no upper bound (`4294967297` generations wraps to 1); seed cast as D3. |
| W3 | web | `predict.js` `log(x<=0)` returns −Inf/NaN differently from the core's NaN (no practical effect today; comment and parity test omit it). Stale `ALLOW_MEMORY_GROWTH` comment in `web/wasm/CMakeLists.txt`. |

### D. Usability and verification gaps

| id | finding |
|---|---|
| U1 | Neither R nor Python can interrupt a running fit (no `R_CheckUserInterrupt`/`PyErr_CheckSignals`, and the core has no cancel hook beyond `timeout_seconds`/`max_evals`). A default fit ignores Ctrl-C and Jupyter's interrupt until it finishes. Not recorded anywhere. |
| U2 | CI never builds with OpenMP disabled, although CLAUDE.md requires the serial fallback to stay correct and complete. |

## 2. Plan

Ordered so that work running at the same time touches disjoint files. Each implementer works
in its own git worktree, builds and tests there (R into a private library, Python into a
private venv/target), and does not push.

**Phase 1 — behaviour-neutral fixes (parallel).** Search trajectory at default is unchanged;
fixed-seed guard tests must keep passing unmodified.
- R layer: R1, R2, R3, R4, R-side of D3.
- Python layer: P1, P2, P3, Python-side of D3.
- Web/WASM: W1, W2, W3.
- Units: D4.
- CI: U2 (core build + ctest with `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON`, both OSes).

**Phase 2 — parity and gradient fixes in the core (parallel with Phase 1, own files).**
- Search: C1, C2 (remove the clamp; keep only an overflow guard far above any reachable
  exponent, e.g. 700), C3, C4. Update `docs/28`/`29`, the `hall_of_fame.hpp` comment, and
  the fixed-seed guard tests whose expected trajectories legitimately change (say which and
  why).
- AD: D1 in all three paths, bit-identical between them; finite-difference tests at negative
  base with integer exponent; update `docs/69` §8.
- Evidence: a short Feynman run before/after (medians over seeds) to check nothing regressed;
  a full run is a follow-up.

**Phase 3 — after Phases 1–2 are merged (touches core and every binding).**
- D2: seed 0 draws entropy in one place in the core; the result reports the seed used so a
  run stays reproducible.
  **Done.** `run_evolution` swaps in a copy of the options with a drawn seed when `seed == 0`
  (`std::random_device` mixed with the high-resolution clock, splitmix64-finalised, nonzero, < 2^53);
  nonzero seeds bind the caller's options unchanged (bit-identical). `SearchResult::seed_used` is
  surfaced as R `seed_used`, Python `result.seed_used` / `SymbolicRegressor.seed_used_`, and the
  WASM result's `seed_used`. Defaults: R and Python `seed = 0` (now genuinely non-deterministic,
  as in PySR); the web GUI default stays 1. Tests: `test_seed_entropy` (core), `test-island.R`,
  `test_rsymbolic2.py`.
- U1: a cancel hook in the core polled at the per-epoch serial point and forwarded into the
  optimiser's existing stop path; wired to `R_CheckUserInterrupt` (via `R_ToplevelExec`) and
  `PyErr_CheckSignals` (reacquiring the GIL).
- C5: no code change (kept by decision, §3).

## 3. Decision (C5)

C5: PySR runs the full budget by default; rsymbolic2 stops at `loss < 1e-10`. Matching PySR
means exactly-solvable problems always run all 2800 generations (minutes instead of
seconds). CLAUDE.md's parity rule says match; the cost is user-visible run time.

**Decided 2026-12-19 by the project owner: keep the early stop.** `target_loss = 1e-10`
stays the default in C++, R and Python. Recorded as a deliberate divergence in
`docs/28` §F; `target_loss = 0` gives PySR's full-budget behaviour.

## 4. U1 implemented: cooperative cancel hook

`SearchOptions::cancel_hook` (`std::function<bool()>`, empty by default) lets a host stop a
running search; the search then winds down exactly like `timeout_seconds` (every stop
closure fires, the epoch loop ends, the hall of fame built so far is returned as a normal
finite result).

- **Threading.** The hook is invoked only on the thread that called `run_evolution`:
  OpenMP thread 0 of the island team (the encountering thread) between generations and
  inside the constant optimiser's stop polls (throttled to one call per 50 ms), and the
  caller itself at the epoch serial point after the team has joined (unthrottled). Other
  workers only read an atomic flag, so a binding may call into R or Python from the hook,
  and the hook never throws across an OpenMP region (docs/73). With no hook, every poll is
  a single untaken branch and the search and RNG stream are bit-identical (standalone
  `test_cancel_hook`: an inert hook gives the same result; the fixed-seed guard tests are
  unchanged).
- **Worst-case latency at defaults.** Request to stop is bounded by one constant-optimiser
  step on thread 0, or, once thread 0 has run out of islands, by the remaining time of the
  last running island's share of the epoch (28 generations of one island) because nothing
  polls while thread 0 waits at the barrier. Measured on Windows with all cores, default
  31 islands, `target_loss = 0`: 0.03-0.05 s at 200 rows, 0.05-0.09 s at 5000 rows.
- **R.** The hook runs `R_CheckUserInterrupt` inside `R_ToplevelExec`, so the longjmp it
  raises on a pending interrupt lands inside `R_ToplevelExec` and never crosses a C++
  frame. After the core returns, the bridge destroys everything it built and returns a
  sentinel list (`list(interrupted = TRUE)`) instead of a result. The R wrapper
  (`symbolic_regression()`) then signals a genuine condition of class
  `c("interrupt", "condition")` with `signalCondition()` and calls
  `invokeRestart("abort")`: calling handlers and `tryCatch(..., interrupt = )` see it as for
  a console Ctrl-C, and with no handler the abort restart returns to the top level. The
  call returns no result. This uses public API only; an earlier version re-raised from C++
  with `Rf_onintr`, which is not part of R's API and may be flagged by `R CMD check`'s
  non-API entry-point check (R >= 4.5), so it was replaced. There is no automated R test (a real Ctrl-C needs a second process);
  verified manually on Windows by sending `CTRL_C_EVENT` to an `Rscript` child fitting with
  `generations = 200000`: the `interrupt` handler ran, and a later fit in the same session
  worked.
- **Python.** The search runs with the GIL released; the hook re-takes it
  (`py::gil_scoped_acquire`) and calls `PyErr_CheckSignals()`. A non-zero return (the
  `KeyboardInterrupt` raised by the Python handler) is recorded, the hook returns true, and
  after the core returns with the GIL held the binding throws `py::error_already_set()`, so
  the caller sees `KeyboardInterrupt` and no result. `python/tests/test_interrupt.py` uses
  `_thread.interrupt_main()` from a timer thread (the same path as Ctrl-C and Jupyter's
  interrupt; portable) against a fit that would otherwise run for minutes.
- **WASM.** Unchanged: the hook is left empty and the web GUI keeps its own stop mechanism.
- **Pre-existing, not part of U1.** `test_verbosity_does_not_change_result` fails in about
  2% of runs on the unmodified base too: two identical fixed-seed fits occasionally return
  different Pareto members at default thread counts (`n_threads = 1` and the default also
  give different results for the same seed). Worth a separate look at thread-count
  dependence under early stop.

## 5. Fixed-seed non-determinism on FMA-default toolchains (2026-12-19)

**Symptom.** On GitHub's `ubuntu-26.04` runners the Python determinism tests failed in
4 of 5 full pytest runs: two identical fixed-seed fits in one process returned different
results (e.g. `n_populations = 1`, `seed = 9`, `warmup_maxsize_by = 0.5` flipped between two
expressions in 89 of 300 pairs). Local machines never reproduced it.

**Root cause.** Two ingredients, each harmless alone:

1. *FP contraction.* That runner's GCC 15.2 defaults to `-march=x86-64-v3` (FMA enabled),
   and GCC contracts `a * b + c` into one FMA by default. Our local GCC (and Rtools) default
   to baseline x86-64, where no FMA instruction exists.
2. *Alignment-dependent code path.* `sse_current()` (`evolutionary_search.cpp`) returned
   `kInf` from *inside* its point loop. GCC 15 at `-O3` vectorizes such an early-break loop
   behind a runtime alignment check on `pred`/`y`
   (`-fopt-info-vec`: "loop versioned for vectorization to enhance alignment"). The scalar
   version fused `sse += r * r` into an FMA; the vector version squared in a vector register
   and added lane by lane, rounding twice. Which version ran depended on where the heap had
   placed the evaluator's pool, so the same tree with the same constants got an SSE one ulp
   apart between two fits (a divergence trace on the runner showed exactly that, at the
   first differing event), and the search trajectory forked.

This explains every earlier observation: `OMP_NUM_THREADS=1`, `taskset`, and the glibc
tunables only changed the heap layout (the OpenMP scratch pool is sized by the thread
count), and `-O2`/`RelWithDebInfo` builds do not version this loop, so they were
deterministic (their different answer is a different, equally deterministic, code
generation). Threads, LTO and AVX-512 were not involved: a later runner without AVX-512
(EPYC 7763) reproduced it, `-O3` without LTO reproduced it, and building with
`-ffp-contract=off` removed it.

**Fix.** The non-finite test in `sse_current()` moved from an early `return` inside the point
loop to a flag checked once per tile, so the loop is no longer an early-break loop and is not
versioned on alignment. The returned value is identical (any non-finite residual still yields
`kInf`; later tiles are still skipped). On toolchains without FMA contraction (Windows/Rtools,
MSVC, baseline-x86-64 Linux, WASM) the arithmetic is unchanged, so default-path results do not
move there: the fixed-seed guard tests in ctest, testthat and pytest pass unmodified. On an
FMA-default toolchain the result is now deterministic (on the runner, always the expression
the unfixed build returned most often); it can still differ from a non-FMA build of the same
seed, like the libm differences already accepted between platforms (docs/67).

Not adopted: `-ffp-contract=off` in the build files. It removes the whole class, but
`R CMD check` reports any `-f...` flag in `PKG_CXXFLAGS` as non-portable, so it could not be
applied to the R package, and it would change results on FMA-default toolchains. The
regression test below guards the class instead.

**Regression test.** `test_deterministic_across_heap_layouts` (standalone
`test_evolutionary_search`) repeats the failing fit 24 times while holding padding blocks of
varying size to move the heap, and requires every result to equal the first. On the runner
it failed 3 of 3 times on the unfixed core and passed with the fix; locally it fails on the
unfixed core when built with `-O3 -march=x86-64-v3` (with or without LTO).

**Evidence on the runner** (diag runs 50480933021 and 50482145702, CI-style
`pip install ./python`): unfixed 55/200 and 89/300 mismatching `warm` pairs, `verb` pairs
also mismatching, pytest failing in 4 of 5 runs; fixed 0/300 `warm`, 0/200 `verb`, 0/300 with
the CI test extras imported first, pytest 5 of 5 passing.

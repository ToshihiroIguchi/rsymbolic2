# 91. Why the `interference` deceptive basin wins: the landscape is a needle, not a slope

**Date:** 2026-10-24

## Purpose

docs/38 showed that both PySR and rsymbolic2 mostly end in the deceptive basin
`(I1+I2)·(1+α·cos δ)` instead of the true `I1 + I2 + 2·√(I1·I2)·cos δ`. docs/44 §5
(seed oracle) showed that the full true expression, once seeded, is held and polished in
10/10 runs, while *partial* true structure (`sqrt(x0*x1)`, `sqrt_cos`) is discarded
(0/10), and called the failure "retention-bound".

That left one question open: **is the partial structure discarded because the search
mis-handles it (selection or disruption), or because it genuinely is a worse candidate?**
The two readings point to different remedies. This document answers it with a
deterministic landscape measurement; no engine change.

## Method

`benchmarks/diag_basin_landscape.R`. Every candidate is a hand-written expression with
free constants, fitted by 50-start BFGS plus Nelder–Mead (R `optim`). This is an
evaluation-only substitute for the core's self-LM: it bounds the *attainable* NMSE of a
structure and does not touch the search. Complexity is the core's node count. The
"ladder" is the path to the true form; the "basin" is the deceptive family. Ladder
rungs with free linear coefficients (`c1*(a+b)+c2*…`) are included so the ladder is
not a straw man. Search fronts are from a fresh run on the current HEAD
(`diag_interference.R seeds=10 gens=2800`, parity config, 19 s median per run).
Positive control: the true form must reach NMSE ≈ 0 (it does: 0.0).

Pre-registered rule: if every ladder rung below the true form's complexity (13) is worse
than the basin at the same complexity, the basin is a property of the problem (H1) and
the dynamics hypotheses (H2 selection pressure, H3 mutation/migration disruption) are not
needed to explain the discard. If some rung ties or wins, go to a retention trace.

## Result

Attainable NMSE (lower is better):

| complexity | ladder rung (best of the rungs at that size) | basin (best at that size) |
|---:|---|---|
| 8  | `a+b+c·cos d` 1.5e-1 | `(a+b)(c+cos d)` **6.8e-3** |
| 9  | `c·√(ab)·cos d` 2.4 | (front 6.8e-3) |
| 10 | `c1(a+b)+c2·cos d` 1.4e-1; `a+b+c·√(ab)` 8.9e-1 | `(a+b)(c1+c2 cos d)` **5.3e-3** |
| 12 | `c1(a+b)+c2·√(ab)` 8.9e-1 | (front 4.5e-3) |
| **13** | **`a+b+c·√(ab)·cos d` 0.0** | (front best 4.1e-3) |
| 15 | `c1(a+b)+c2·√(ab)·cos d` 0.0 | (front 2.6e-3) |

- **Every rung below the complete form is 1–2+ orders of magnitude worse than the basin
  at the same complexity**, even with free linear coefficients. `√(ab)` without `cos d`,
  or `cos d` without `√(ab)`, gives almost no loss reduction (NMSE 0.14–0.89, against the
  basin's 5e-3).
- **The complete form drops to exactly 0** at complexity 13 (and 15 with free
  coefficients), 3 orders below anything the basin reaches there. The landscape is an
  all-or-nothing needle: the loss gives no gradient from the basin toward the structure.
- The basin's own refinements (`c3^log(b/a)²`, complexity 18, 2.5e-6) approximate
  `2√(ab)/(a+b)` and shrink slowly, which matches the "crawl 6.8e-3 → 1e-3 while bloating"
  behaviour in docs/38.

H1 holds under the pre-registered rule, so the Stage-2 retention trace was **not run**.

## What this changes in the earlier reading

1. **docs/44 §5's "retention-bound" is better stated as "needle landscape".** A seeded
   partial structure scores 0.14–0.89 NMSE next to basin members at 5e-3. Dropping it is
   correct selection, not a retention fault. The seed-oracle result (0/10 partial, 10/10
   full) is exactly what a needle predicts: the full form is held because it is better by
   orders of magnitude; partial forms are dropped because they are worse by orders.
2. **Discovery therefore requires assembling `√(ab)`, `cos d` and the `a+b` sum in a
   single step** (a crossover or a subtree mutation landing the whole combination), not
   climbing there incrementally. That is a hit-or-miss event whose rate depends on
   population size × generations, which is consistent with the budget response (docs/43,
   44, 47) and with PySR's ~13 % luck (docs/38).
3. **No selection-side or optimiser-side lever is implicated.** Re-weighting parsimony,
   retention, or diversity cannot rescue a rung that is 100× worse on loss; the ladder
   offers no intermediate that any of them could favour. Only raising the per-step
   probability of the assembling event (budget; already documented) helps.

## Current-HEAD observation (unplanned)

On the current HEAD, `interference` at the parity 2800 generations recovered **1/10**
runs (seed 2: NMSE 5.5e-23 at complexity 21; the expression is the true form with
`0.606531^log(x0)` = `x0^-0.5` encoding the square root), against 0/15 in docs/38, and
a run takes ~19 s instead of ~66 s. The tree is different from docs/38's (UCRT libm,
safe-operator semantics, docs/67–77), so this is not comparable one-for-one, and 1/10
is within the noise of the ~13 % PySR rate. It is recorded, not claimed as an
improvement; a proper multi-seed re-measurement belongs to the next benchmark refresh.

## Limits of this result

- The parity cost (adaptive-parsimony normalised) was **not** computed. It was not needed:
  the rungs lose on raw loss by 1–2 orders, and the frequency-based factor depends on
  the run's size histogram. It cannot be excluded that parsimony pressure matters at the
  margin among near-tied basin members; that is a different question from the discard.
- Fitting uses R `optim`, not self-LM. Attainable-loss values are lower bounds for the
  structure; the conclusion rests on orders-of-magnitude gaps, not on the last digit.
- Hand-written rungs are a sample of the ladder, not an exhaustive enumeration of all
  structures with complexity < 13. They are the natural sub-expressions of the true form.

## Decision

No engine change and no new opt-in. The deceptive basin is a property of the objective
landscape, and the only parity-legal lever remains the documented budget. Further
algorithmic work on this problem would have to *create* gradient (e.g. a different
objective or structural-mutation operator), which is an exceed-PySR ambition on a
single problem and is not pursued here (CLAUDE.md: no speculative scope).

## Reproduction

```
Rscript benchmarks/diag_interference.R seeds=10 gens=2800 timeout=200 tag=s91_2800
Rscript benchmarks/diag_basin_landscape.R starts=50 front=benchmarks/results/diag_interference_s91_2800_front.csv tag=s91
```

Artefacts: `benchmarks/results/diag_interference_s91_2800_{runs,front}.csv`,
`diag_basin_landscape_s91.csv`.

See also: docs/38 (the basin), docs/44 §5 (seed oracle), docs/43/47 (budget response).

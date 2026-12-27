# 94. Predictions use full-precision constants

## Problem

`to_string()` prints constants with `%.6g`, and `predict()` in R, Python and the web GUI
parsed that displayed string back. Predictions therefore used rounded constants and did
not reproduce the reported loss. Measured on one fit, `1 - R^2` of `3.49e-5` became
`4.17e-5`; near-exact fits went from a loss of about `1e-25` to about `1e-9`. The effect
grows with the size of the constants relative to the residual: a shift such as
`x - 1999.87654321` printed as `1999.88` moves every prediction by `0.0035`.

PySR predicts with full-precision constants, so this was a parity defect in addition to
an accuracy one.

## Design

- The displayed strings (`expression`, `recommended`, the simplified forms, LaTeX,
  SymPy) are unchanged byte for byte (`docs/48` D2).
- The core gains `to_string_exact()`: the same renderer as `to_string()`, with the
  constant format as the only difference (`%.17g`, which reproduces every finite double
  bit for bit).
- Every binding returns `expression_exact` and `recommended_exact`, plus
  `expression_exact` per Pareto member. `SearchResult` carries no new field: each binding
  renders the trees it already holds. Printed tables do not show the new fields.
- One helper per language picks the string to evaluate:
  - no `expression` argument: `recommended_exact`;
  - a string equal to a displayed `expression` of this fit: that model's exact form (the
    lowest-loss one when several models print alike);
  - any other string: evaluated as written;
  - objects saved by an earlier version, without the fields: the displayed string.
- The web GUI selects a model by row, not by string, so its helper
  (`evaluationExpression` in `predict.js`) takes the row's exact form.

## What it does not cover

Copy buttons, CSV export, LaTeX and SymPy still carry six digits, as do expression strings
pasted into other tools. The `erf`, domain-edge and libm differences between the host
language and the engine (`docs/62`, `docs/69`, `docs/77`) are unaffected.

## Evidence

Tests compare `sum((y - predict)^2)` with the reported loss to `1e-9` relative, with a
floor of `1e-20 * sst` for near-exact fits, on data with `x` near 2000: R
(`test-predict.R`), Python (`test_predict_exact.py`) and the WASM parity test. Each also
checks that the six-digit string alone misses that bound. `test_tree_eval.cpp` checks that
`to_string_exact()` -> `parse_expression()` returns every constant bit for bit.

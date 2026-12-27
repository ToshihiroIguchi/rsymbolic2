# SPDX-License-Identifier: Apache-2.0
# Part of rsymbolic2, Copyright 2026 Toshihiro Iguchi.
"""Predictions reproduce the reported loss (docs/94).

The offset (x near 2000) is what makes six-digit constants visible: rounding
1999.87654321 to 1999.88 shifts every prediction, far beyond the tolerance used here.
"""

import pickle

import numpy as np
import pytest

from rsymbolic2 import (
    SymbolicRegressionResult,
    SymbolicRegressor,
    symbolic_regression,
)

_SEARCH = dict(
    unary_ops=[], binary_ops=["add", "sub", "mul"], population_size=60,
    n_populations=4, generations=100, seed=1, n_threads=2, verbosity=0,
)


def _data(noise):
    x = 2000 + np.linspace(-3, 3, 40)
    y = 1.2345678901 * (x - 1999.87654321) + noise * np.sin(7 * np.arange(1, 41))
    return x.reshape(-1, 1), y


def _shown_loss(res, shown):
    """The loss a displayed string stands for: the lowest among models printing alike."""
    losses = [m["loss"] for m in res.pareto_front if m["expression"] == shown]
    if res.expression == shown:
        losses.append(res.loss)
    return min(losses)


def _bound(y, loss):
    return 1e-9 * loss + 1e-20 * float(np.sum((y - y.mean()) ** 2))


def _miss(y, pred, loss):
    return abs(float(np.sum((y - pred) ** 2)) - loss)


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_predictions_reproduce_the_reported_loss(noise):
    X, y = _data(noise)
    res = symbolic_regression(X, y, **_SEARCH)
    best = res.pareto_front[res.best_index]["loss"]
    assert _miss(y, res.predict(X), best) <= _bound(y, best)
    for shown in [res.expression, res.recommended] + [
        m["expression"] for m in res.pareto_front
    ]:
        loss = _shown_loss(res, shown)
        assert _miss(y, res.predict(X, expression=shown), loss) <= _bound(y, loss), shown


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_estimator_score_and_plot_use_the_exact_form(noise):
    X, y = _data(noise)
    model = SymbolicRegressor(**_SEARCH).fit(X, y)
    res = model.result_
    best = res.pareto_front[res.best_index]["loss"]
    assert _miss(y, model.predict(X), best) <= _bound(y, best)
    sst = float(np.sum((y - y.mean()) ** 2))
    assert model.score(X, y) == pytest.approx(1 - best / sst, rel=1e-12, abs=1e-12)

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ax = res.plot(kind="fit", X=X, y=y)
    drawn = ax.lines[0].get_ydata()  # sorted by x, which is already ascending
    assert _miss(y, drawn, best) <= _bound(y, best)
    matplotlib.pyplot.close(ax.figure)


def test_results_without_the_exact_fields_fall_back_to_the_displayed_strings():
    X, y = _data(0.0)
    res = symbolic_regression(X, y, **_SEARCH)
    best = res.pareto_front[res.best_index]["loss"]

    old = pickle.loads(pickle.dumps(res))
    del old.expression_exact, old.recommended_exact
    for member in old.pareto_front:
        del member["expression_exact"]
    literal = res.predict(X, expression="+" + res.recommended)  # not one of the fit's own
    np.testing.assert_array_equal(old.predict(X), literal)
    np.testing.assert_array_equal(old.predict(X, expression=old.recommended), literal)
    # The six-digit string misses the reported loss, which is what the exact fields
    # repair: without this the tests above would not discriminate.
    assert _miss(y, old.predict(X), best) > _bound(y, best)

    raw = {
        "expression": "x0", "loss": 0.0, "complexity": 1, "recommended": "x0",
        "best_index": 0,
        "pareto_front": {
            "complexity": [1], "loss": [0.0], "score": [0.0],
            "expression": ["x0"], "latex": ["x_{0}"],
        },
    }
    bare = SymbolicRegressionResult(raw, n_features=1)
    assert bare.expression_exact is None and bare.recommended_exact is None
    np.testing.assert_array_equal(bare.predict([[1.0], [2.0]]), [1.0, 2.0])
    np.testing.assert_array_equal(
        bare.predict([[1.0], [2.0]], expression="x0"), [1.0, 2.0]
    )


def test_models_printing_alike_resolve_to_the_lowest_loss_exact_form():
    raw = {
        "expression": "(x0 + 1)", "loss": 1.0, "complexity": 3,
        "recommended": "(x0 + 1)", "best_index": 0,
        "expression_exact": "(x0 + 1.0000002)",
        "recommended_exact": "(x0 + 1.0000001)",
        "pareto_front": {
            "complexity": [3, 4], "loss": [2.0, 1.0], "score": [0.0, 0.5],
            "expression": ["(x0 + 1)", "(x0 + 1)"], "latex": ["", ""],
            "expression_exact": ["(x0 + 1.0000001)", "(x0 + 1.0000002)"],
        },
    }
    res = SymbolicRegressionResult(raw, n_features=1)
    assert res.predict([[0.0]])[0] == 1.0000001
    assert res.predict([[0.0]], expression="(x0 + 1)")[0] == 1.0000002

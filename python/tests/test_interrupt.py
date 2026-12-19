"""A running fit can be interrupted (docs/92 U1).

`_thread.interrupt_main()` is the same mechanism a Jupyter "interrupt kernel" or a
console Ctrl-C ends in: it marks SIGINT pending for the main thread's Python-level
handler, which PyErr_CheckSignals (polled by the core's cancel hook) turns into
KeyboardInterrupt. It is portable (Windows and POSIX), so no platform skip is needed.
"""

import _thread
import threading
import time

import numpy as np
import pytest

from rsymbolic2 import symbolic_regression


def _data():
    X = np.linspace(-3, 3, 200).reshape(-1, 1)
    y = np.sin(3 * X[:, 0]) * X[:, 0] + 0.5
    return X, y


def test_keyboard_interrupt_stops_a_long_fit_quickly():
    X, y = _data()
    # target_loss=0 disables the early stop, so the default 2800-generation budget would
    # run for minutes: only the interrupt can end this call within the bound below.
    timer = threading.Timer(1.0, _thread.interrupt_main)
    t0 = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            symbolic_regression(X, y, target_loss=0.0, seed=1, verbosity=0)
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 20.0, f"interrupt took {elapsed:.1f}s to take effect"


def test_fit_still_works_after_an_interrupt():
    X = np.linspace(-5, 5, 30).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 1.7
    res = symbolic_regression(X, y, unary_ops=[], population_size=60, generations=40,
                              seed=5, verbosity=0)
    assert res.loss >= 0.0

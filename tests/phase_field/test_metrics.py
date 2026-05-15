from __future__ import annotations

import numpy as np

from walrus_tusk.phase_field.metrics import (
    compute_error_metrics,
    compute_history_monotonicity_violation_fraction,
)


def test_compute_error_metrics_exact_match() -> None:
    x = np.ones((2, 3), dtype=np.float32)
    m = compute_error_metrics(x, x)
    assert m["mse"] == 0.0
    assert m["mae"] == 0.0
    assert m["max_abs"] == 0.0


def test_history_monotonicity_violation_fraction() -> None:
    # time-first
    h = np.array([0.0, 1.0, 0.5, 2.0], dtype=np.float32)
    frac = compute_history_monotonicity_violation_fraction(h)
    assert 0.0 < frac < 1.0

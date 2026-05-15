from __future__ import annotations

from typing import Any

import torch


def _as_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.as_tensor(x, dtype=torch.float32)


def compute_error_metrics(pred: Any, target: Any) -> dict[str, float]:
    pred_t = _as_tensor(pred)
    target_t = _as_tensor(target)
    if pred_t.shape != target_t.shape:
        raise ValueError(
            f"Pred/target shape mismatch: {tuple(pred_t.shape)} vs {tuple(target_t.shape)}"
        )
    diff = pred_t - target_t
    mse = torch.mean(diff * diff).item()
    mae = torch.mean(torch.abs(diff)).item()
    max_abs = torch.max(torch.abs(diff)).item()
    return {
        "mse": float(mse),
        "mae": float(mae),
        "max_abs": float(max_abs),
    }


def compute_history_monotonicity_violation_fraction(history_rollout: Any) -> float:
    """Return fraction of adjacent steps where history decreases.

    A physically consistent cumulative history should be non-decreasing in time.
    """

    hist = _as_tensor(history_rollout)
    if hist.ndim < 1:
        return 0.0
    if hist.shape[0] < 2:
        return 0.0
    delta = hist[1:] - hist[:-1]
    violations = (delta < 0).float().mean().item()
    return float(violations)

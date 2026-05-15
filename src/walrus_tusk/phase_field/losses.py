from __future__ import annotations

from typing import Any

import torch


class TargetWeightedMAE:
    """MAE that gives moving target pixels more influence.

    Walrus training passes normalized deltas to the loss when prediction_type=delta.
    Plain spatial MAE can be dominated by pixels with near-zero target delta, which
    encourages static rollouts on sparse crack-growth fields.
    """

    def __init__(
        self,
        *,
        target_weight: float = 8.0,
        target_scale: float = 1.0,
        max_weight: float = 16.0,
    ) -> None:
        if target_scale <= 0:
            raise ValueError("target_scale must be positive")
        if max_weight < 1:
            raise ValueError("max_weight must be at least 1")
        self.target_weight = float(target_weight)
        self.target_scale = float(target_scale)
        self.max_weight = float(max_weight)

    def __call__(
        self,
        y_pred: torch.Tensor,
        y_ref: torch.Tensor,
        metadata: Any,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        del metadata
        error = torch.abs(y_pred - y_ref)
        weight = 1.0 + self.target_weight * torch.abs(y_ref.detach()) / self.target_scale
        weight = torch.clamp(weight, max=self.max_weight)

        spatial_dims = tuple(range(2, y_pred.ndim - 1))
        if not spatial_dims:
            return error

        weighted_error = (error * weight).sum(dim=spatial_dims)
        weight_sum = weight.sum(dim=spatial_dims).clamp_min(eps)
        return weighted_error / weight_sum

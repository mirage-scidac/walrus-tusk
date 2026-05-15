from __future__ import annotations

import torch

from walrus_tusk.phase_field.losses import TargetWeightedMAE


def test_target_weighted_mae_returns_batch_time_channel_loss() -> None:
    loss_fn = TargetWeightedMAE(target_weight=4.0, target_scale=1.0, max_weight=8.0)
    y_ref = torch.zeros(2, 3, 4, 5, 1)
    y_pred = torch.ones_like(y_ref)

    loss = loss_fn(y_pred, y_ref, metadata=None)

    assert loss.shape == (2, 3, 1)
    assert torch.allclose(loss, torch.ones_like(loss))


def test_target_weighted_mae_emphasizes_moving_targets() -> None:
    loss_fn = TargetWeightedMAE(target_weight=10.0, target_scale=1.0, max_weight=20.0)
    y_ref = torch.tensor([[[[[0.0], [1.0]]]]])
    y_pred = torch.tensor([[[[[1.0], [0.0]]]]])

    weighted = loss_fn(y_pred, y_ref, metadata=None)

    assert weighted.shape == (1, 1, 1)
    assert torch.allclose(weighted, torch.ones_like(weighted))


def test_target_weighted_mae_weights_larger_target_errors_more() -> None:
    loss_fn = TargetWeightedMAE(target_weight=10.0, target_scale=1.0, max_weight=20.0)
    y_ref = torch.tensor([[[[[0.0], [1.0]]]]])
    y_pred = torch.tensor([[[[[1.0], [1.0]]]]])

    weighted = loss_fn(y_pred, y_ref, metadata=None)

    assert weighted.item() < 0.5

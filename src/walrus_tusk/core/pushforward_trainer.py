"""Walrus Trainer subclass adding detached/pushforward-style autoregressive training.

Confined entirely to walrus-tusk: this overrides only ``Trainer.rollout_model`` and
reuses the base class's existing (already-correct) eval-mode rollout/denormalization
logic to generate a pseudo-observation, so no changes to the ``walrus`` package are
required. See experiment notes for the context-window bookkeeping this relies on.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from walrus.trainer.training import Trainer

logger = logging.getLogger("walrus")


class PushforwardTrainer(Trainer):
    """Trainer that optionally replaces the last context frame with the model's own
    one-step prediction before the normal (teacher-forced) training forward pass.

    This is the "pushforward trick" (Brandstetter, Worrall & Welling, ICLR 2022):
    the pseudo-observation is generated under ``torch.no_grad()`` so gradients flow
    only through the real training forward pass, not through the generator pass.

    Given a sample with ``n_steps_input`` ground-truth context frames
    ``s1..sN`` (``batch["input_fields"]``) and one held-out frame ``s(N+1)``
    (``batch["output_fields"]``), with pushforward enabled this:

    1. Runs the model (``train=False``, i.e. the existing eval-mode rollout path)
       on the first ``N - 1`` frames ``s1..s(N-1)`` to predict ``s(N)``, calling
       that prediction ``pN``.
    2. Splices ``pN`` in place of the true ``sN`` to form a new ``N``-frame window
       ``[s1 .. s(N-1), pN]``.
    3. Runs the normal training forward/backward pass on this window. The target
       stays ``output_fields = s(N+1)``, which was never part of either forward
       pass's input, so the supervision at the final (causal) position is a
       genuine forecast, not circular.

    Note: with Walrus's dense per-position causal training loss, the
    second-to-last position's target is ``pN`` itself (the model matching its own
    earlier guess) rather than true ``sN`` - a minor redundant loss term, not
    addressed here. See experiment notes for why this is an accepted trade-off
    for this first pass.
    """

    def __init__(
        self,
        *args: Any,
        pushforward_enabled: bool = False,
        pushforward_rate: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pushforward_enabled = pushforward_enabled
        self.pushforward_rate = pushforward_rate

    def _apply_pushforward(
        self, model: torch.nn.Module, batch: dict, formatter
    ) -> dict:
        """Return a copy of ``batch`` with the last context frame replaced by a
        detached one-step model prediction generated from the preceding frames."""
        input_fields = batch["input_fields"]
        n_steps_input = input_fields.shape[1]
        if n_steps_input < 2:
            logger.warning(
                "pushforward: n_steps_input=%d is too short to drop a frame for "
                "generation; skipping augmentation for this batch.",
                n_steps_input,
            )
            return batch

        gen_batch = dict(batch)
        gen_batch["input_fields"] = input_fields[:, : n_steps_input - 1, ...]
        gen_batch["output_fields"] = input_fields[:, n_steps_input - 1 : n_steps_input, ...]

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                y_pred_gen, _ = super().rollout_model(
                    model, gen_batch, formatter, train=False
                )
        finally:
            if was_training:
                model.train()

        pseudo_frame = y_pred_gen.detach().to(
            device=input_fields.device, dtype=input_fields.dtype
        )
        new_input_fields = torch.cat(
            [input_fields[:, : n_steps_input - 1, ...], pseudo_frame], dim=1
        )

        augmented = dict(batch)
        augmented["input_fields"] = new_input_fields
        return augmented

    def rollout_model(
        self,
        model: torch.nn.Module,
        batch: dict,
        formatter,
        train: bool = True,
        fake_pass: bool = False,
    ):
        if (
            train
            and self.pushforward_enabled
            and not fake_pass
            and torch.rand(()).item() < self.pushforward_rate
        ):
            batch = self._apply_pushforward(model, batch, formatter)
        return super().rollout_model(
            model, batch, formatter, train=train, fake_pass=fake_pass
        )

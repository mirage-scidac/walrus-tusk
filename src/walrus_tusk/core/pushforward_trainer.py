"""Walrus Trainer subclass adding detached/pushforward-style autoregressive training.

Confined entirely to walrus-tusk: this overrides only ``Trainer.rollout_model`` and
reuses the base class's existing (already-correct) eval-mode rollout/denormalization
logic to generate a pseudo-observation, so no changes to the ``walrus`` package are
required. See experiment notes for the context-window bookkeeping this relies on.
"""

from __future__ import annotations

import logging
from typing import Any, Union

import torch
from walrus.trainer.training import Trainer

logger = logging.getLogger("walrus")

StepsSpec = Union[int, tuple]  # an int, or a (min, max) pair sampled per batch


def _normalize_steps_spec(spec: Any, name: str) -> StepsSpec:
    """Validate/normalize a steps config value into an int or a (min, max) int pair.

    Accepts a plain int, or any 2-element sequence (tuple, list, OmegaConf
    ListConfig, ...) giving an inclusive [min, max] range to sample from per
    batch. A degenerate range (min == max) collapses to a plain int.
    """
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"{name} must be >= 1, got {spec}")
        return spec
    try:
        values = list(spec)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an int or a two-element (min, max) sequence, got {spec!r}"
        ) from exc
    if len(values) != 2:
        raise ValueError(
            f"{name} range must have exactly 2 elements (min, max), got {spec!r}"
        )
    lo, hi = int(values[0]), int(values[1])
    if lo < 1 or hi < lo:
        raise ValueError(f"{name} range must satisfy 1 <= min <= max, got ({lo}, {hi})")
    return lo if lo == hi else (lo, hi)


def _sample_steps(spec: StepsSpec) -> int:
    if isinstance(spec, int):
        return spec
    lo, hi = spec
    return int(torch.randint(lo, hi + 1, (1,)).item())


class PushforwardTrainer(Trainer):
    """Trainer that replaces the trailing ``pushforward_steps`` frames of the
    training context with the model's own chained, detached predictions before
    the normal (teacher-forced) training forward pass.

    This is the "pushforward trick" (Brandstetter, Worrall & Welling, ICLR
    2022): the pseudo-observations are generated under ``torch.no_grad()``, so
    gradients flow only through the real training forward pass, never through
    the generator chain.

    ``pushforward_steps`` accepts either a fixed int or a ``(min, max)``
    range, in which case a fresh value ``K`` is sampled uniformly per batch.

    Given a sample with ``n_steps_input`` ground-truth context frames
    ``s1..sN`` (``batch["input_fields"]``) and one held-out frame ``s(N+1)``
    (``batch["output_fields"]``), with ``pushforward_steps`` sampling ``K``:

    1. Seeds a running context with the first ``N - K`` true frames
       ``s1..s(N-K)``.
    2. Runs the model (``train=False``, i.e. the existing eval-mode rollout
       path) on that context to predict the next frame, appends the
       prediction to the context, and repeats ``K`` times total - each
       generation call sees one more (now partly self-generated) frame of
       context than the last.
    3. The resulting ``N``-frame window ``[s1..s(N-K), p(N-K+1)..pN]`` (the
       first ``N - K`` frames true, the last ``K`` frames chained
       predictions) is run through the normal training forward/backward
       pass. The target stays ``output_fields = s(N+1)``, which was never
       part of any forward pass's input, so the supervision at the final
       (causal) position is a genuine forecast, not circular.

    ``K = 1`` (the default, when enabled) is the original single-frame
    pushforward: context ``s1..s(N-1)`` predicts ``sN``. ``K = 2`` with
    ``N = 8`` matches the "6gt + 2 predictions" extension discussed for this
    model. No change to ``n_steps_input``/``n_steps_output`` or the dataset
    is needed for any ``K < N`` - the extra predicted frames replace earlier
    *context* positions, never the held-out target.

    Note: with Walrus's dense per-position causal training loss, each of the
    ``K`` positions immediately preceding a newly-introduced pseudo-frame has
    its own earlier guess as its training target (the model matching itself)
    rather than the true frame - a minor redundant loss term per pushforward
    step, not addressed here. See experiment notes for why this is an
    accepted trade-off for this first pass.
    """

    def __init__(
        self,
        *args: Any,
        pushforward_enabled: bool = False,
        pushforward_rate: float = 1.0,
        pushforward_steps: StepsSpec = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pushforward_enabled = pushforward_enabled
        self.pushforward_rate = pushforward_rate
        self.pushforward_steps = _normalize_steps_spec(
            pushforward_steps, "pushforward_steps"
        )

    @staticmethod
    def _next_true_frame(batch: dict, idx: int) -> torch.Tensor:
        """The true frame immediately after position ``idx`` (0-indexed) of the
        original ``batch["input_fields"]`` - whether it's still inside
        ``input_fields`` or is the held-out ``output_fields``."""
        input_fields = batch["input_fields"]
        n = input_fields.shape[1]
        if idx < n:
            return input_fields[:, idx : idx + 1, ...]
        return batch["output_fields"]

    def _apply_pushforward(
        self, model: torch.nn.Module, batch: dict, formatter
    ) -> dict:
        """Return a copy of ``batch`` with the last (sampled) ``pushforward_steps``
        context frames replaced by chained, detached model predictions generated
        from the preceding (true, then increasingly self-generated) frames."""
        input_fields = batch["input_fields"]
        n_steps_input = input_fields.shape[1]
        k = _sample_steps(self.pushforward_steps)
        if k > n_steps_input - 1:
            logger.warning(
                "pushforward: pushforward_steps=%d exceeds available context "
                "(n_steps_input=%d); clamping to %d.",
                k,
                n_steps_input,
                max(0, n_steps_input - 1),
            )
            k = n_steps_input - 1
        if k < 1:
            logger.warning(
                "pushforward: no true seed context frames available "
                "(n_steps_input=%d); skipping augmentation for this batch.",
                n_steps_input,
            )
            return batch

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                context = input_fields[:, : n_steps_input - k, ...]
                for _ in range(k):
                    gen_batch = dict(batch)
                    gen_batch["input_fields"] = context
                    # Discarded placeholder target - only y_pred is used below.
                    gen_batch["output_fields"] = self._next_true_frame(
                        batch, context.shape[1]
                    )
                    y_pred_gen, _ = super().rollout_model(
                        model, gen_batch, formatter, train=False
                    )
                    pseudo_frame = y_pred_gen.detach().to(
                        device=input_fields.device, dtype=input_fields.dtype
                    )
                    context = torch.cat([context, pseudo_frame], dim=1)
        finally:
            if was_training:
                model.train()

        augmented = dict(batch)
        augmented["input_fields"] = context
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

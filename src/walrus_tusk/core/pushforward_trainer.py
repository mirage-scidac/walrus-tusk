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


def _normalize_optional_steps_spec(spec: Any, name: str) -> StepsSpec | None:
    return None if spec is None else _normalize_steps_spec(spec, name)


def _sample_steps(spec: StepsSpec) -> int:
    if isinstance(spec, int):
        return spec
    lo, hi = spec
    return int(torch.randint(lo, hi + 1, (1,)).item())


class PushforwardTrainer(Trainer):
    """Trainer adding two independent, composable training-time augmentations
    on top of Walrus's normal (teacher-forced) training forward pass:

    - ``context_steps``: how many of the dataset-provided context frames to
      actually use this batch (a random per-batch truncation, if given a
      range). This does *not* touch ``n_steps_input``/the dataset - it is a
      runtime sub-selection of whatever window the dataloader hands over.
    - ``pushforward_steps``: how many of the (possibly truncated) context's
      trailing frames to replace with the model's own chained, detached
      predictions (the "pushforward trick": Brandstetter, Worrall & Welling,
      ICLR 2022). The pseudo-observations are generated under
      ``torch.no_grad()``, so gradients flow only through the real training
      forward pass, never through the generator chain.

    Both accept either a fixed int or a ``(min, max)`` range, in which case a
    fresh value is sampled uniformly per batch.

    Given a sample with ``n_steps_input`` ground-truth context frames
    ``s1..sN`` (``batch["input_fields"]``) and one held-out frame ``s(N+1)``
    (``batch["output_fields"]``):

    1. If ``context_steps`` is set, sample an effective length ``C <= N``
       and truncate the context to ``s1..sC``. The target becomes ``s(C+1)``
       - still a true frame, taken from the original (untruncated) sample,
       so this is a smaller but still fully-supervised one-step-ahead task.
       If ``context_steps`` is unset, ``C = N`` and the target is the
       dataset's own ``output_fields = s(N+1)``.
    2. If ``pushforward_steps`` is enabled, sample ``K <= C - 1`` and seed a
       running context with the first ``C - K`` true frames. Run the model
       (``train=False``, the existing eval-mode rollout path) on that
       context to predict the next frame, append the prediction, and repeat
       ``K`` times - each generation call sees one more (now partly
       self-generated) frame of context than the last.
    3. The resulting ``C``-frame window (``C - K`` true frames followed by
       ``K`` chained predictions) is run through the normal training
       forward/backward pass, against the target from step 1. That target
       was never part of any forward pass's input, so the supervision at the
       final (causal) position is a genuine forecast, not circular.

    ``pushforward_steps = 1`` (the default, when enabled) is the original
    single-frame pushforward. ``pushforward_steps = 2`` with ``N = 8``
    matches the "6gt + 2 predictions" extension discussed for this model. No
    change to ``n_steps_input``/``n_steps_output`` or the dataset is needed
    for either knob - both operate purely on the batch already provided.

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
        context_steps: StepsSpec | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pushforward_enabled = pushforward_enabled
        self.pushforward_rate = pushforward_rate
        self.pushforward_steps = _normalize_steps_spec(
            pushforward_steps, "pushforward_steps"
        )
        self.context_steps = _normalize_optional_steps_spec(
            context_steps, "context_steps"
        )

    @staticmethod
    def _next_true_frame(batch: dict, idx: int) -> torch.Tensor:
        """The true frame immediately after position ``idx`` (0-indexed) of the
        original, untruncated ``batch["input_fields"]`` - whether it's still
        inside ``input_fields`` or is the held-out ``output_fields``."""
        input_fields = batch["input_fields"]
        n = input_fields.shape[1]
        if idx < n:
            return input_fields[:, idx : idx + 1, ...]
        return batch["output_fields"]

    def _apply_context_truncation(self, batch: dict) -> dict:
        """Return a copy of ``batch`` restricted to a (possibly randomly sampled)
        shorter leading context, with the target recomputed to the true frame
        that now immediately follows it."""
        assert self.context_steps is not None
        input_fields = batch["input_fields"]
        n = input_fields.shape[1]
        effective_n = max(1, min(_sample_steps(self.context_steps), n))
        if effective_n == n:
            return batch

        augmented = dict(batch)
        augmented["input_fields"] = input_fields[:, :effective_n, ...]
        augmented["output_fields"] = self._next_true_frame(batch, effective_n)
        return augmented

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
        if train and not fake_pass:
            if self.context_steps is not None:
                batch = self._apply_context_truncation(batch)
            if (
                self.pushforward_enabled
                and torch.rand(()).item() < self.pushforward_rate
            ):
                batch = self._apply_pushforward(model, batch, formatter)
        return super().rollout_model(
            model, batch, formatter, train=train, fake_pass=fake_pass
        )

from unittest.mock import patch

import pytest
import torch
from walrus.trainer.training import Trainer

from walrus_tusk.core.pushforward_trainer import (
    PushforwardTrainer,
    _normalize_optional_steps_spec,
    _normalize_steps_spec,
)


def _make_trainer(
    pushforward_enabled: bool = True,
    pushforward_rate: float = 1.0,
    pushforward_steps=1,
    context_steps=None,
) -> PushforwardTrainer:
    trainer = PushforwardTrainer.__new__(PushforwardTrainer)
    trainer.pushforward_enabled = pushforward_enabled
    trainer.pushforward_rate = pushforward_rate
    trainer.pushforward_steps = pushforward_steps
    trainer.context_steps = context_steps
    return trainer


def test_normalize_steps_spec_accepts_int() -> None:
    assert _normalize_steps_spec(3, "x") == 3


def test_normalize_steps_spec_collapses_degenerate_range() -> None:
    assert _normalize_steps_spec((2, 2), "x") == 2


def test_normalize_steps_spec_accepts_list_and_keeps_range() -> None:
    assert _normalize_steps_spec([1, 4], "x") == (1, 4)


def test_normalize_steps_spec_rejects_non_positive_int() -> None:
    with pytest.raises(ValueError, match="x"):
        _normalize_steps_spec(0, "x")


def test_normalize_steps_spec_rejects_inverted_range() -> None:
    with pytest.raises(ValueError, match="x"):
        _normalize_steps_spec((4, 1), "x")


def test_normalize_steps_spec_rejects_wrong_length_sequence() -> None:
    with pytest.raises(ValueError, match="x"):
        _normalize_steps_spec([1, 2, 3], "x")


def test_normalize_optional_steps_spec_passes_through_none() -> None:
    assert _normalize_optional_steps_spec(None, "x") is None


def test_init_normalizes_steps_specs() -> None:
    instance = PushforwardTrainer.__new__(PushforwardTrainer)
    with patch.object(Trainer, "__init__", lambda self, *a, **k: None):
        PushforwardTrainer.__init__(
            instance, pushforward_steps=[1, 3], context_steps=(4, 4)
        )
    assert instance.pushforward_steps == (1, 3)
    assert instance.context_steps == 4  # degenerate range collapsed to int


def test_init_rejects_non_positive_pushforward_steps() -> None:
    instance = PushforwardTrainer.__new__(PushforwardTrainer)
    # Stub out Trainer.__init__'s heavy dependencies (datamodule, optimizer, ...);
    # we're only exercising PushforwardTrainer's own validation here.
    with patch.object(Trainer, "__init__", lambda self, *a, **k: None):
        with pytest.raises(ValueError, match="pushforward_steps"):
            PushforwardTrainer.__init__(instance, pushforward_steps=0)


def test_apply_pushforward_splices_predicted_frame_and_preserves_target() -> None:
    trainer = _make_trainer()
    model = torch.nn.Module()

    input_fields = torch.arange(8 * 2 * 3, dtype=torch.float32).reshape(1, 8, 2, 3)
    output_fields = torch.full((1, 1, 2, 3), 99.0)
    batch = {
        "input_fields": input_fields,
        "output_fields": output_fields,
        "metadata": "meta",
    }
    pseudo_frame = torch.full((1, 1, 2, 3), -1.0)
    captured_gen_batch: dict = {}

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        assert train is False, "generator call must run in eval mode"
        captured_gen_batch.update(batch_)
        return pseudo_frame, None

    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        augmented = trainer._apply_pushforward(model, batch, formatter=None)

    # Generator call sees only the first 7 (of 8) true context frames as input,
    # with the 8th true frame as a (discarded) placeholder target.
    assert torch.equal(captured_gen_batch["input_fields"], input_fields[:, :7, ...])
    assert torch.equal(captured_gen_batch["output_fields"], input_fields[:, 7:8, ...])

    # Spliced window: s1..s7 (true) + p8 (pseudo). True s8 is dropped from the window.
    expected_input = torch.cat([input_fields[:, :7, ...], pseudo_frame], dim=1)
    assert torch.equal(augmented["input_fields"], expected_input)

    # The genuinely held-out target (s9) must be untouched by the splice.
    assert torch.equal(augmented["output_fields"], output_fields)
    assert augmented["metadata"] == "meta"


def test_apply_pushforward_chains_multiple_steps() -> None:
    trainer = _make_trainer(pushforward_steps=2)
    model = torch.nn.Module()

    input_fields = torch.arange(8 * 2 * 3, dtype=torch.float32).reshape(1, 8, 2, 3)
    output_fields = torch.full((1, 1, 2, 3), 99.0)
    batch = {
        "input_fields": input_fields,
        "output_fields": output_fields,
        "metadata": "meta",
    }
    pseudo_7 = torch.full((1, 1, 2, 3), -7.0)
    pseudo_8 = torch.full((1, 1, 2, 3), -8.0)
    gen_calls: list[dict] = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        assert train is False
        gen_calls.append(dict(batch_))
        return (pseudo_7, None) if len(gen_calls) == 1 else (pseudo_8, None)

    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        augmented = trainer._apply_pushforward(model, batch, formatter=None)

    assert len(gen_calls) == 2

    # Step 1: context = s1..s6 (6 true frames), predicting p7.
    assert torch.equal(gen_calls[0]["input_fields"], input_fields[:, :6, ...])
    assert torch.equal(gen_calls[0]["output_fields"], input_fields[:, 6:7, ...])

    # Step 2: context = s1..s6 + p7 (7 frames), predicting p8.
    expected_step2_input = torch.cat([input_fields[:, :6, ...], pseudo_7], dim=1)
    assert torch.equal(gen_calls[1]["input_fields"], expected_step2_input)
    assert torch.equal(gen_calls[1]["output_fields"], input_fields[:, 7:8, ...])

    # Final window: s1..s6 (true) + p7 + p8 (chained predictions) = 8 frames.
    expected_final = torch.cat([input_fields[:, :6, ...], pseudo_7, pseudo_8], dim=1)
    assert torch.equal(augmented["input_fields"], expected_final)
    # The genuinely held-out target (s9) is still untouched.
    assert torch.equal(augmented["output_fields"], output_fields)


def test_apply_pushforward_restores_training_mode_after_generation() -> None:
    trainer = _make_trainer()
    model = torch.nn.Linear(2, 2)
    model.train()

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        assert model_.training is False, "model must be in eval() during generation"
        return torch.zeros(1, 1, 2), None

    batch = {"input_fields": torch.zeros(1, 4, 2), "output_fields": torch.zeros(1, 1, 2)}
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        trainer._apply_pushforward(model, batch, formatter=None)

    assert model.training is True


def test_apply_pushforward_skips_when_context_too_short() -> None:
    trainer = _make_trainer()
    model = torch.nn.Module()
    batch = {"input_fields": torch.zeros(1, 1, 2), "output_fields": torch.zeros(1, 1, 2)}

    # No rollout_model call should happen at all for a single-frame context.
    with patch.object(Trainer, "rollout_model") as mock_rollout:
        augmented = trainer._apply_pushforward(model, batch, formatter=None)

    mock_rollout.assert_not_called()
    assert augmented is batch


def test_apply_pushforward_clamps_steps_exceeding_available_context() -> None:
    trainer = _make_trainer(pushforward_steps=8)
    model = torch.nn.Module()
    # 8 frames of context; pushforward_steps=8 would leave zero true seed frames,
    # so this should clamp to 7 (not skip) and still run 7 generator sub-calls.
    input_fields = torch.arange(8 * 2.0).reshape(1, 8, 2)
    batch = {"input_fields": input_fields, "output_fields": torch.zeros(1, 1, 2)}
    gen_calls = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        gen_calls.append(batch_["input_fields"].shape[1])
        return torch.zeros(1, 1, 2), None

    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        augmented = trainer._apply_pushforward(model, batch, formatter=None)

    assert gen_calls == [1, 2, 3, 4, 5, 6, 7]  # clamped k=7: seed context of 1 true frame
    assert augmented["input_fields"].shape[1] == 8


def test_apply_pushforward_steps_range_samples_within_bounds() -> None:
    trainer = _make_trainer(pushforward_steps=(1, 3))
    model = torch.nn.Module()
    input_fields = torch.arange(8 * 2.0).reshape(1, 8, 2)
    batch = {"input_fields": input_fields, "output_fields": torch.zeros(1, 1, 2)}

    seen_gen_call_counts = set()
    for _ in range(30):
        call_count = {"n": 0}

        def fake_rollout_model(
            self, model_, batch_, formatter_, train=True, fake_pass=False, _cc=call_count
        ):
            _cc["n"] += 1
            return torch.zeros(1, 1, 2), None

        with patch.object(Trainer, "rollout_model", fake_rollout_model):
            trainer._apply_pushforward(model, batch, formatter=None)
        seen_gen_call_counts.add(call_count["n"])

    assert seen_gen_call_counts.issubset({1, 2, 3})
    assert len(seen_gen_call_counts) > 1  # actually varies across calls


def test_apply_context_truncation_recomputes_target_from_true_frame() -> None:
    trainer = _make_trainer(context_steps=4)
    input_fields = torch.arange(8 * 2.0).reshape(1, 8, 2)
    output_fields = torch.full((1, 1, 2), 99.0)
    batch = {"input_fields": input_fields, "output_fields": output_fields, "metadata": "m"}

    augmented = trainer._apply_context_truncation(batch)

    assert torch.equal(augmented["input_fields"], input_fields[:, :4, ...])
    # New target is the true frame right after the truncated window (s5),
    # not the dataset's original held-out output_fields (s9).
    assert torch.equal(augmented["output_fields"], input_fields[:, 4:5, ...])
    assert augmented["metadata"] == "m"


def test_apply_context_truncation_noop_when_full_length_sampled() -> None:
    trainer = _make_trainer(context_steps=8)
    batch = {
        "input_fields": torch.zeros(1, 8, 2),
        "output_fields": torch.zeros(1, 1, 2),
    }

    augmented = trainer._apply_context_truncation(batch)

    assert augmented is batch


def test_rollout_model_composes_context_truncation_then_pushforward() -> None:
    trainer = _make_trainer(
        pushforward_enabled=True, pushforward_rate=1.0, pushforward_steps=1, context_steps=4
    )
    input_fields = torch.arange(8 * 2.0).reshape(1, 8, 2)
    batch = {"input_fields": input_fields, "output_fields": torch.full((1, 1, 2), 99.0)}
    pseudo_frame = torch.full((1, 1, 2), -1.0)
    seen_batches = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        seen_batches.append((dict(batch_), train))
        if not train:
            return pseudo_frame, None
        return "pred", "ref"

    model = torch.nn.Module()
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        result = trainer.rollout_model(model, batch, formatter=None, train=True)

    assert result == ("pred", "ref")
    (gen_batch, gen_train), (train_batch, train_train) = seen_batches
    assert gen_train is False
    assert train_train is True
    # Context truncated to s1..s3 (4-1 for the single pushforward step), predicting p4.
    assert torch.equal(gen_batch["input_fields"], input_fields[:, :3, ...])
    # Final training window: s1..s3 (true) + p4, target = s5 (true frame after truncation).
    expected_train_input = torch.cat([input_fields[:, :3, ...], pseudo_frame], dim=1)
    assert torch.equal(train_batch["input_fields"], expected_train_input)
    assert torch.equal(train_batch["output_fields"], input_fields[:, 4:5, ...])


def test_rollout_model_skips_augmentation_when_disabled() -> None:
    trainer = _make_trainer(pushforward_enabled=False)
    calls = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        calls.append(batch_)
        return "pred", "ref"

    model = torch.nn.Module()
    batch = {"input_fields": torch.zeros(1, 4, 2)}
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        trainer.rollout_model(model, batch, formatter=None, train=True)

    assert len(calls) == 1
    assert calls[0] is batch


def test_rollout_model_skips_augmentation_during_eval() -> None:
    trainer = _make_trainer(pushforward_enabled=True, pushforward_rate=1.0)
    calls = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        calls.append(batch_)
        return "pred", "ref"

    model = torch.nn.Module()
    batch = {"input_fields": torch.zeros(1, 4, 2)}
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        trainer.rollout_model(model, batch, formatter=None, train=False)

    assert len(calls) == 1
    assert calls[0] is batch


def test_rollout_model_skips_augmentation_for_fake_pass() -> None:
    trainer = _make_trainer(pushforward_enabled=True, pushforward_rate=1.0)
    calls = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        calls.append(batch_)
        return "pred", "ref"

    model = torch.nn.Module()
    batch = {"input_fields": torch.zeros(1, 4, 2)}
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        trainer.rollout_model(model, batch, formatter=None, train=True, fake_pass=True)

    assert len(calls) == 1
    assert calls[0] is batch


def test_rollout_model_augments_then_calls_real_training_pass() -> None:
    trainer = _make_trainer(pushforward_enabled=True, pushforward_rate=1.0)
    input_fields = torch.arange(8 * 2.0).reshape(1, 8, 2)
    output_fields = torch.full((1, 1, 2), 99.0)
    batch = {"input_fields": input_fields, "output_fields": output_fields}
    pseudo_frame = torch.full((1, 1, 2), -1.0)
    seen_batches = []

    def fake_rollout_model(self, model_, batch_, formatter_, train=True, fake_pass=False):
        seen_batches.append((dict(batch_), train))
        if not train:
            return pseudo_frame, None
        return "pred", "ref"

    model = torch.nn.Module()
    with patch.object(Trainer, "rollout_model", fake_rollout_model):
        result = trainer.rollout_model(model, batch, formatter=None, train=True)

    assert result == ("pred", "ref")
    assert len(seen_batches) == 2
    (gen_batch, gen_train), (train_batch, train_train) = seen_batches
    assert gen_train is False
    assert train_train is True
    expected_input = torch.cat([input_fields[:, :7, ...], pseudo_frame], dim=1)
    assert torch.equal(train_batch["input_fields"], expected_input)
    assert torch.equal(train_batch["output_fields"], output_fields)

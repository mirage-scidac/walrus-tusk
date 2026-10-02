from unittest.mock import patch

import torch
from walrus.trainer.training import Trainer

from walrus_tusk.core.pushforward_trainer import PushforwardTrainer


def _make_trainer(
    pushforward_enabled: bool = True, pushforward_rate: float = 1.0
) -> PushforwardTrainer:
    trainer = PushforwardTrainer.__new__(PushforwardTrainer)
    trainer.pushforward_enabled = pushforward_enabled
    trainer.pushforward_rate = pushforward_rate
    return trainer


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

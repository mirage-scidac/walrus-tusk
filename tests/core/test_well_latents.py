"""Latent extraction on Walrus plumbing for The Well-format data (pooled and per-block)."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from walrus_tusk.core import well_rollout as wr
from walrus_tusk.core.extract_all_latents import FORMAT_VERSION_WELL, extract_all_latents
from walrus_tusk.core.latent_extraction import _load_sample, extract_latents

from test_well_rollout import N_INPUT, run  # noqa: F401  (fixture: tiny Well dataset + config)


class _Mixing(nn.Module):
    def forward(self, x):
        return x * 1.0


class _Block(nn.Module):
    """Stand-in for a Walrus processor block: temporal then spatial mixing."""

    def __init__(self) -> None:
        super().__init__()
        self.time_mixing = _Mixing()
        self.space_mixing = _Mixing()

    def forward(self, x):
        t = self.time_mixing(x)
        s = self.space_mixing(t.reshape(t.shape[0] * t.shape[1], *t.shape[2:]))
        return s.reshape(t.shape)


class PersistenceModel(nn.Module):
    """Two processor blocks; predicts a zero delta (persistence of the last input frame)."""

    causal_in_time = False

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.calls = 0

    def forward(self, x, field_indices, bcs, metadata=None):
        self.calls += 1
        h = x
        for block in self.blocks:
            h = block(h)
        return torch.zeros_like(x[-1:]) + 0.0 * h[-1:]


@pytest.fixture()
def model(monkeypatch) -> PersistenceModel:
    dummy = PersistenceModel()
    monkeypatch.setattr(wr, "_load_model", lambda plan, device: dummy)
    return dummy


def _engine(run) -> wr.WellInference:
    return wr.WellInference.load(
        checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
        dataset_path=run["valid"], device="cpu",
    )


def test_teacher_forced_batch_slices_true_frames(run, model):
    engine = _engine(run)
    trajectory = engine.trajectory(0)
    full = torch.cat([trajectory.batch["input_fields"], trajectory.batch["output_fields"]], dim=1)
    for step in (0, 4):
        window = wr.teacher_forced_batch(trajectory.batch, step)
        assert torch.equal(window["input_fields"], full[:, step : step + N_INPUT])
        assert torch.equal(window["output_fields"], full[:, step + N_INPUT : step + N_INPUT + 1])
        # Persistence through Trainer.rollout_model: one prediction = last true input frame.
        y_pred, y_ref = engine.rollout(window, max_steps=1)
        assert y_pred.shape[1] == 1
        np.testing.assert_allclose(
            engine.unpad(y_pred, trajectory)[0, 0].numpy(),
            engine.unpad(full[:, step + N_INPUT - 1 : step + N_INPUT], trajectory)[0, 0].numpy(),
            atol=1e-5,
        )


def test_pooled_latents_use_walrus_path(run, model, tmp_path):
    out = tmp_path / "latents.npz"
    with pytest.warns(RuntimeWarning):
        result = extract_latents(
            checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
            dataset_path=run["valid"], output_path=out, device="cpu",
        )
    assert result["engine"] == "walrus_mixed_well_dataset+trainer_rollout_model"
    with np.load(out) as payload:
        kinds = payload["embedding_kind"]
        steps = {name: 12 - N_INPUT if "0000000" in name else 9 - N_INPUT for name in set(payload["trajectory_path"])}
        assert (kinds == "autoregressive").sum() == (kinds == "teacher_forced").sum() == sum(steps.values())
        assert payload["timestep"].min() == N_INPUT  # first predicted frame
        assert "density_mean" in payload.files  # constant the loader provides
        assert "g_c_mean" not in payload.files  # listed in the config, never loaded
        metadata = json.loads(str(payload["metadata_json"]))
    assert metadata["rollout_settings"]["model_states"] == 3
    assert metadata["rollout_settings"]["configured_constants_not_loaded"] == ["g_c"]
    # Each autoregressive step and each teacher-forced window is exactly one model call.
    assert model.calls == 2 * sum(steps.values())


def test_pooled_latents_refuse_to_resume_generic_reader_output(run, model, tmp_path):
    out = tmp_path / "latents.npz"
    np.savez(
        out,
        trajectory_id=np.asarray(["a"]), trajectory_path=np.asarray(["a"]),
        sample_index=np.asarray([0]), timestep=np.asarray([1]), embedding_kind=np.asarray(["autoregressive"]),
        embedding=np.zeros((1, 3), dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"format": "walrus_tusk_latent_embeddings_npz"})),
    )
    with pytest.raises(ValueError, match="Cannot resume"):
        extract_latents(
            checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
            dataset_path=run["valid"], output_path=out, device="cpu",
        )


def test_well_file_never_reaches_the_generic_reader(run):
    with pytest.raises(ValueError, match="Walrus' own dataset"):
        _load_sample(
            run["valid"] / "sample_0000000.hdf5", input_steps=N_INPUT,
            variable_field_names=("damage",), constant_field_names=(), layout_path=None,
        )


def test_per_block_activations_use_walrus_path(run, model, tmp_path):
    out = tmp_path / "activations"
    with pytest.warns(RuntimeWarning):
        result = extract_all_latents(
            checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
            dataset_path=run["valid"], output_dir=out, device="cpu", include_teacher_forced=True,
        )
    assert result["engine"] == "walrus_mixed_well_dataset+trainer_rollout_model"
    files = sorted(Path(p) for p in result["output_files"])
    assert len(files) == 2
    with h5py.File(files[0], "r") as handle:
        assert handle.attrs["format_version"] == FORMAT_VERSION_WELL
        assert bool(handle.attrs["complete"])
        assert json.loads(handle.attrs["constant_field_names"]) == ["density"]
        assert json.loads(handle.attrs["configured_constant_field_names"]) == ["density", "g_c"]
        frames = handle["frames"]
        teacher = handle["teacher_forced/frames"]
        n_out = int(handle.attrs["extracted_rollout_frames"])
        assert len(frames) == len(teacher) == n_out
        first = frames[f"timestep_{N_INPUT:08d}"]
        assert sorted(first["processor"]) == ["block_000", "block_001"]
        temporal = first["processor/block_001/temporal"]
        spatial = first["processor/block_001/spatial"]
        assert temporal.shape[0] == N_INPUT and spatial.shape[:2] == temporal.shape[:2]
        assert np.asarray(first["context_timesteps"]).tolist() == list(range(N_INPUT))


def test_per_block_output_must_not_be_inside_dataset(run, model):
    with pytest.raises(ValueError, match="outside the dataset directory"):
        extract_all_latents(
            checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
            dataset_path=run["valid"], output_dir=run["valid"] / "acts", device="cpu",
        )

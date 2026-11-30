from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from walrus_tusk.core.dataset_selector import PredictionSample
from walrus_tusk.core.extract_all_latents import (
    _teacher_forced_samples,
    extract_all_latents,
)


class DummyTemporalAttention(nn.Module):
    def __init__(self, offset: float, *, mark_time: bool = False) -> None:
        super().__init__()
        self.offset = offset
        self.mark_time = mark_time

    def forward(self, x, return_att=False):
        output = x + self.offset
        if self.mark_time:
            marker_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            marker = torch.arange(x.shape[0], device=x.device).reshape(marker_shape)
            output = output + 1000.0 * marker
        return output, []


class DummySpatialAttention(nn.Module):
    def __init__(self, offset: float) -> None:
        super().__init__()
        self.offset = offset

    def forward(self, x, bcs=None, return_att=False):
        return x + self.offset, []


class DummyProcessorBlock(nn.Module):
    def __init__(self, block_index: int) -> None:
        super().__init__()
        self.time_mixing = DummyTemporalAttention(
            10.0 + block_index,
            mark_time=block_index == 0,
        )
        self.space_mixing = DummySpatialAttention(100.0 + block_index)

    def forward(self, x, bcs=None, return_att=False):
        time_steps, batch_size = x.shape[:2]
        x, _ = self.time_mixing(x, return_att=return_att)
        x = x.reshape(time_steps * batch_size, *x.shape[2:])
        x, _ = self.space_mixing(x, bcs, return_att=return_att)
        x = x.reshape(time_steps, batch_size, *x.shape[1:])
        return x, []


class DummyAttentionModel(nn.Module):
    causal_in_time = True

    def __init__(self, n_states: int) -> None:
        super().__init__()
        self.n_states = n_states
        self.weight = nn.Parameter(torch.ones(()))
        self.blocks = nn.ModuleList([DummyProcessorBlock(0), DummyProcessorBlock(1)])

    def forward(self, x, field_indices, boundary_conditions, metadata=None):
        for block in self.blocks:
            x, _ = block(x, boundary_conditions)
        return torch.zeros_like(x) * self.weight


def _write_checkpoint_and_config(tmp_path: Path) -> tuple[Path, Path]:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    model = DummyAttentionModel(n_states=2)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": model.state_dict()}}, checkpoint_dir / "full_checkpoint.pt")

    effective_config = tmp_path / "effective_config.yaml"
    cfg = {
        "model": {"_target_": f"{__name__}.DummyAttentionModel"},
        "trainer": {
            "revin": {
                "_target_": "walrus.trainer.normalization_strat.SamplewiseRevNormalization",
                "_partial_": True,
            },
            "prediction_type": "full",
            "max_rollout_steps": 3,
        },
        "data": {
            "wandb_data_name": "unit_dataset",
            "field_index_map_override": {"damage": 0, "density": 1},
            "variable_field_names": ["damage"],
            "constant_field_names": ["density"],
            "module_parameters": {"n_steps_input": 2},
        },
        "walrus_tusk": {
            "variable_field_names": ["damage"],
            "constant_field_names": ["density"],
        },
    }
    OmegaConf.save(OmegaConf.create(cfg), effective_config)
    return checkpoint_dir, effective_config


def _write_hdf5(path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    damage = np.arange(1 * 5 * 3 * 4, dtype=np.float32).reshape(1, 5, 3, 4)
    density = np.full((1, 3, 4), 0.5, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_ids", data=np.asarray([b"sample-a"]))
        fields = handle.create_group("fields")
        fields.create_dataset("damage", data=damage)
        constants = handle.create_group("constants")
        constants.create_dataset("density", data=density)


def test_extract_all_latents_stores_complete_attention_activations(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "sample.h5"
    output_dir = tmp_path / "all_latents"
    _write_hdf5(data_path)

    result = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_dir,
        max_rollout_frames=2,
        random_seed=17,
        only_last=True,
        device="cpu",
    )

    assert result["num_trajectories"] == 1
    assert result["num_rollout_frames"] == 2
    assert result["processor_blocks"] == 2
    output_path = Path(result["output_files"][0])
    with h5py.File(output_path, "r") as handle:
        assert bool(handle.attrs["complete"])
        assert handle.attrs["aggregation"] == "none"
        assert int(handle.attrs["base_random_seed"]) == 17
        assert sorted(handle["frames"]) == ["timestep_00000002", "timestep_00000003"]
        frame = handle["frames/timestep_00000002"]
        np.testing.assert_array_equal(frame["context_timesteps"], [0, 1])
        assert bool(frame.attrs["complete"])
        temporal0 = frame["processor/block_000/temporal"][:]
        spatial0 = frame["processor/block_000/spatial"][:]
        temporal1 = frame["processor/block_001/temporal"][:]
        spatial1 = frame["processor/block_001/spatial"][:]
        assert handle.attrs["temporal_selection"] == "last_causal_keepdim"
        assert temporal0.shape == (1, 1, 2, 3, 4)
        assert spatial0.shape == temporal0.shape
        assert temporal1.shape == temporal0.shape
        assert spatial1.shape == temporal0.shape
        assert float(temporal0.min()) > 500.0
        np.testing.assert_allclose(spatial0, temporal0 + 100.0)
        np.testing.assert_allclose(temporal1, spatial0 + 11.0)
        np.testing.assert_allclose(spatial1, temporal1 + 101.0)
        assert frame["processor/block_000/temporal"].attrs["axis_order"] == "T,B,C,X0,X1"

    resumed = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_dir,
        max_rollout_frames=2,
        random_seed=17,
        only_last=True,
        device="cpu",
    )
    assert resumed["skipped_trajectories"] == 1


def test_extract_all_latents_keeps_full_context_by_default(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "sample.h5"
    output_dir = tmp_path / "all_context_latents"
    _write_hdf5(data_path)

    result = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_dir,
        max_rollout_frames=1,
        include_teacher_forced=True,
        device="cpu",
    )

    with h5py.File(result["output_files"][0], "r") as handle:
        assert handle.attrs["temporal_selection"] == "all_context_timesteps"
        activation = handle[
            "frames/timestep_00000002/processor/block_000/temporal"
        ]
        assert activation.shape == (2, 1, 2, 3, 4)
        teacher_activation = handle[
            "teacher_forced/frames/timestep_00000002/processor/block_000/temporal"
        ]
        assert teacher_activation.shape == activation.shape


def test_extract_all_latents_accepts_exact_h5_output_path(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "sample.h5"
    output_path = tmp_path / "nested" / "fixed_latents.h5"
    _write_hdf5(data_path)

    result = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_path,
        max_rollout_frames=1,
        device="cpu",
    )

    assert result["output_dir"] == str(output_path.parent.resolve())
    assert result["output_files"] == [str(output_path.resolve())]
    assert output_path.is_file()
    with h5py.File(output_path, "r") as handle:
        assert bool(handle.attrs["complete"])


def test_extract_all_latents_stores_teacher_forced_activations(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "sample.h5"
    output_path = tmp_path / "teacher_forced_latents.h5"
    _write_hdf5(data_path)

    result = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_path,
        max_rollout_frames=2,
        only_last=True,
        include_teacher_forced=True,
        device="cpu",
    )

    assert result["capture_modes"] == ["autoregressive", "teacher_forced"]
    assert result["num_autoregressive_frames"] == 2
    assert result["num_teacher_forced_frames"] == 2
    with h5py.File(output_path, "r") as handle:
        assert bool(handle.attrs["complete"])
        assert json.loads(handle.attrs["capture_modes"]) == [
            "autoregressive",
            "teacher_forced",
        ]
        assert bool(handle["teacher_forced"].attrs["complete"])
        np.testing.assert_array_equal(
            handle["frames/timestep_00000002/processor/block_000/temporal"],
            handle[
                "teacher_forced/frames/timestep_00000002/processor/block_000/temporal"
            ],
        )
        autoregressive = handle[
            "frames/timestep_00000003/processor/block_000/temporal"
        ][:]
        teacher_forced = handle[
            "teacher_forced/frames/timestep_00000003/processor/block_000/temporal"
        ][:]
        assert autoregressive.shape == teacher_forced.shape == (1, 1, 2, 3, 4)
        assert not np.array_equal(autoregressive, teacher_forced)
        np.testing.assert_array_equal(
            handle["teacher_forced/frames/timestep_00000003/context_timesteps"],
            [1, 2],
        )

    resumed = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_path,
        max_rollout_frames=2,
        only_last=True,
        include_teacher_forced=True,
        device="cpu",
    )
    assert resumed["skipped_trajectories"] == 1
    assert resumed["skipped_autoregressive_trajectories"] == 1
    assert resumed["skipped_teacher_forced_trajectories"] == 1


def test_extract_all_latents_can_add_teacher_forced_to_existing_output(
    tmp_path: Path,
) -> None:
    h5py = pytest.importorskip("h5py")
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "sample.h5"
    output_path = tmp_path / "augment_latents.h5"
    _write_hdf5(data_path)

    extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_path,
        max_rollout_frames=1,
        device="cpu",
    )
    with h5py.File(output_path, "r") as handle:
        original = handle[
            "frames/timestep_00000002/processor/block_000/temporal"
        ][:]
        assert "teacher_forced" not in handle

    result = extract_all_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_dir=output_path,
        max_rollout_frames=1,
        include_teacher_forced=True,
        device="cpu",
    )

    assert result["skipped_autoregressive_trajectories"] == 1
    assert result["skipped_teacher_forced_trajectories"] == 0
    with h5py.File(output_path, "r") as handle:
        np.testing.assert_array_equal(
            handle["frames/timestep_00000002/processor/block_000/temporal"],
            original,
        )
        assert "teacher_forced/frames/timestep_00000002" in handle


def test_teacher_forced_samples_require_reference_fields() -> None:
    sample = PredictionSample(
        input_fields=np.zeros((1, 2, 3, 4, 1), dtype=np.float32),
        n_steps=1,
        variable_field_names=("damage",),
        reference_fields=None,
    )

    with pytest.raises(
        ValueError, match="Teacher-forced extraction requires reference fields"
    ):
        list(
            _teacher_forced_samples(
                sample,
                variable_field_names=("damage",),
                input_steps=2,
                steps=1,
            )
        )


def _block_metadata(precision: str = "fp32") -> dict:
    return {
        "format": "walrus_tusk_full_processor_activations_hdf5",
        "format_version": 3,
        "checkpoint_path": "/ckpt/step_270",
        "effective_config_path": "/run/effective_config.yaml",
        "trajectory_path": "/data/sample_0000001_ext.hdf5",
        "input_steps": 8,
        "processor_blocks": 40,
        "capture_stages": ["temporal", "spatial"],
        "temporal_selection": "last_causal_keepdim",
        "rollout_mode": "autoregressive",
        "base_random_seed": 0,
        "trajectory_random_seed": 1,
        "rollout_settings": {"precision": precision, "amp_enabled": precision != "fp32",
                             "amp_dtype": None, "checkpoint": {"kind": "dcp"}},
    }


def test_per_block_resume_rejects_changed_precision(tmp_path: Path) -> None:
    # A file started in bf16 must not be completed (and relabelled) by an fp32 run.
    import h5py

    from walrus_tusk.core.extract_all_latents import _initialize_or_validate_file

    with h5py.File(tmp_path / "a.h5", "w") as handle:
        _initialize_or_validate_file(handle, _block_metadata("config"))
        _initialize_or_validate_file(handle, _block_metadata("config"))  # same settings: fine
        with pytest.raises(ValueError, match=r"rollout_settings\.precision"):
            _initialize_or_validate_file(handle, _block_metadata("fp32"))

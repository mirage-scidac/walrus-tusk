from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from walrus_tusk.core.latent_extraction import extract_latents


class DummyProcessorBlock(nn.Module):
    def forward(self, x, bcs=None, return_att=False):
        latent = torch.zeros(
            x.shape[0],
            x.shape[1],
            3,
            *x.shape[3:],
            dtype=x.dtype,
            device=x.device,
        )
        latent[:, :, 0] = 1.0
        latent[:, :, 1] = 2.0
        latent[:, :, 2] = 3.0
        return latent, []


class DummyLatentModel(nn.Module):
    causal_in_time = False

    def __init__(self, n_states: int) -> None:
        super().__init__()
        self.n_states = n_states
        self.weight = nn.Parameter(torch.ones(()))
        self.blocks = nn.ModuleList([DummyProcessorBlock()])

    def forward(self, x, field_indices, boundary_conditions, metadata=None):
        latent, _ = self.blocks[0](x, boundary_conditions)
        return torch.zeros_like(x[-1:, :, :1]) * self.weight + latent[-1:, :, :1] * 0.0


def _write_checkpoint_and_config(tmp_path: Path) -> tuple[Path, Path]:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    model = DummyLatentModel(n_states=2)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": model.state_dict()}}, checkpoint_dir / "full_checkpoint.pt")

    effective_config = tmp_path / "effective_config.yaml"
    cfg = {
        "model": {"_target_": f"{__name__}.DummyLatentModel"},
        "trainer": {
            "revin": {
                "_target_": "walrus.trainer.normalization_strat.SamplewiseRevNormalization",
                "_partial_": True,
            },
            "prediction_type": "full",
            "max_rollout_steps": 2,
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


def _write_hdf5(path: Path, *, sample_id: str = "sample-a") -> None:
    h5py = pytest.importorskip("h5py")
    damage = np.arange(1 * 5 * 3 * 4, dtype=np.float32).reshape(1, 5, 3, 4)
    density = np.full((1, 3, 4), 0.5, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_ids", data=np.asarray([sample_id.encode("utf-8")]))
        fields = handle.create_group("fields")
        fields.create_dataset("damage", data=damage)
        constants = handle.create_group("constants")
        constants.create_dataset("density", data=density)


def test_extract_latents_saves_pooled_processor_embeddings(tmp_path: Path) -> None:
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_path = tmp_path / "samples.h5"
    output_path = tmp_path / "latents.npz"
    custom_metric = tmp_path / "custom_metrics.py"
    custom_metric.write_text(
        """
import numpy as np


def squared_damage_error(*, predicted_fields, reference_fields, sample, steps, trajectory_path):
    pred = predicted_fields["damage"].detach().cpu().numpy()[:, :steps]
    ref = np.asarray(reference_fields["damage"], dtype=np.float32)[:, :steps]
    err = pred - ref
    return {"damage_mse_custom": np.mean(err * err, axis=tuple(range(2, err.ndim)))[0]}
""".lstrip(),
        encoding="utf-8",
    )
    _write_hdf5(data_path)

    result = extract_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_path,
        output_path=output_path,
        config_id="unit_config",
        num_rollout_steps=2,
        device="cpu",
        custom_metrics=[f"{custom_metric}:squared_damage_error"],
        include_teacher_forced=True,
    )

    assert result["output_path"] == str(output_path.resolve())
    assert result["num_rows"] == 4
    assert result["embedding_dim"] == 3
    with np.load(output_path) as payload:
        np.testing.assert_allclose(
            payload["embedding"],
            np.asarray(
                [
                    [1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0],
                ],
                dtype=np.float32,
            ),
        )
        assert payload["trajectory_id"].tolist() == ["sample-a"] * 4
        assert payload["timestep"].tolist() == [2, 3, 2, 3]
        assert payload["embedding_kind"].tolist() == [
            "autoregressive",
            "autoregressive",
            "teacher_forced",
            "teacher_forced",
        ]
        np.testing.assert_allclose(payload["density_mean"], [0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(payload["damage_max"], [35.0, 47.0, 35.0, 47.0])
        # Domain-specific columns (e.g. delta_d_max) now come from custom metrics only.
        assert "delta_d_max" not in payload.files
        np.testing.assert_allclose(payload["damage_mae"], [29.5, 41.5, 29.5, 41.5])
        np.testing.assert_allclose(
            payload["damage_mse_custom"],
            [882.1667, 1734.1666, 882.1667, 1734.1666],
            rtol=1e-5,
        )
        np.testing.assert_allclose(payload["paired_latent_l2"], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(payload["latent_l2_to_teacher"], [0.0, 0.0, 0.0, 0.0])
        assert "unit_config" in str(payload["metadata_json"])
        assert "include_teacher_forced" in str(payload["metadata_json"])
        metadata = json.loads(str(payload["metadata_json"]))
        assert set(metadata["provenance"]) == {"walrus_tusk", "walrus"}
        assert set(metadata["provenance"]["walrus_tusk"]) == {"version", "git_commit", "git_dirty"}


def test_extract_latents_resumes_existing_output(tmp_path: Path) -> None:
    checkpoint_dir, effective_config = _write_checkpoint_and_config(tmp_path)
    data_dir = tmp_path / "samples"
    data_dir.mkdir()
    _write_hdf5(data_dir / "sample_a.h5", sample_id="sample-a")
    _write_hdf5(data_dir / "sample_b.h5", sample_id="sample-b")
    output_path = tmp_path / "latents.npz"

    first = extract_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_dir,
        output_path=output_path,
        config_id="unit_config",
        num_rollout_steps=2,
        max_trajectories=1,
        device="cpu",
        include_teacher_forced=False,
        save_every_trajectories=1,
    )
    assert first["completed_trajectories"] == 1
    assert first["extracted_trajectories"] == 1

    resumed = extract_latents(
        checkpoint_path=checkpoint_dir,
        effective_config_path=effective_config,
        dataset_path=data_dir,
        output_path=output_path,
        config_id="unit_config",
        num_rollout_steps=2,
        device="cpu",
        include_teacher_forced=False,
        save_every_trajectories=1,
        resume=True,
    )

    assert resumed["resumed"] is True
    assert resumed["completed_trajectories"] == 2
    assert resumed["extracted_trajectories"] == 1
    assert resumed["skipped_trajectories"] == 1
    with np.load(output_path) as payload:
        assert payload["trajectory_id"].tolist() == [
            "sample-a",
            "sample-a",
            "sample-b",
            "sample-b",
        ]
        metadata = str(payload["metadata_json"])
        assert '"completed_trajectories": 2' in metadata
        assert '"is_partial": false' in metadata


def _resume_metadata(**overrides):
    metadata = {
        "format": "walrus_tusk_latent_embeddings_npz",
        "config_id": "damage",
        "num_rollout_steps": 100,
        "base_seed": 0,
        "rollout_settings": {
            "precision": "fp32",
            "amp_enabled": False,
            "amp_dtype": None,
            "checkpoint": {"kind": "dcp", "dcp_metadata_sha256": "abc", "shard_bytes": 1},
        },
    }
    metadata.update(overrides)
    return metadata


def test_resume_accepts_identical_settings() -> None:
    from walrus_tusk.core.latent_extraction import _validate_resume_metadata

    _validate_resume_metadata(_resume_metadata(), _resume_metadata())


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ({"num_rollout_steps": None}, "num_rollout_steps"),
        ({"base_seed": 1}, "base_seed"),
        (
            {"rollout_settings": {**_resume_metadata()["rollout_settings"], "precision": "config", "amp_enabled": True}},
            "rollout_settings.precision",
        ),
        (
            {"rollout_settings": {**_resume_metadata()["rollout_settings"],
                                  "checkpoint": {"kind": "dcp", "dcp_metadata_sha256": "other", "shard_bytes": 1}}},
            "rollout_settings.checkpoint",
        ),
    ],
)
def test_resume_rejects_changed_inference_settings(override, key) -> None:
    # Resuming into a file written with another cap / seed / precision / checkpoint would mix rows.
    from walrus_tusk.core.latent_extraction import _validate_resume_metadata

    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        _validate_resume_metadata(_resume_metadata(), _resume_metadata(**override))


def test_resume_ignores_settings_absent_from_older_files() -> None:
    from walrus_tusk.core.latent_extraction import _validate_resume_metadata

    old = {"format": "walrus_tusk_latent_embeddings_npz", "config_id": "damage"}
    _validate_resume_metadata(old, _resume_metadata())

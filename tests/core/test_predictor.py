from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch import nn
import yaml

from walrus_tusk.core.dataset_selector import PredictionSample
from walrus_tusk.core.predictor import WalrusPredictor, export_model_bundle


class DummyWalrusModel(nn.Module):
    causal_in_time = False

    def __init__(self, n_states: int) -> None:
        super().__init__()
        self.n_states = n_states
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, x, field_indices, boundary_conditions, metadata=None):
        assert len(boundary_conditions) == x.shape[1]
        assert len(boundary_conditions[0]) == 2
        assert all(len(dim_bcs) == 2 for dim_bcs in boundary_conditions[0])
        return torch.zeros_like(x[-1:]) * self.weight


def _write_bundle_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    model = DummyWalrusModel(n_states=3)
    torch.save({"epoch": 3}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": model.state_dict()}}, checkpoint_dir / "full_checkpoint.pt")

    effective_config = tmp_path / "effective_config.yaml"
    cfg = {
        "model": {"_target_": f"{__name__}.DummyWalrusModel"},
        "trainer": {
            "revin": {
                "_target_": "walrus.trainer.normalization_strat.SamplewiseRevNormalization",
                "_partial_": True,
            },
            "prediction_type": "delta",
            "max_rollout_steps": 2,
        },
        "data": {
            "wandb_data_name": "unit_dataset",
            "field_index_map_override": {"damage": 0, "density": 1, "g_c": 2},
            "variable_field_names": ["damage"],
            "constant_field_names": ["density", "g_c"],
        },
        "walrus_tusk": {
            "variable_field_names": ["damage"],
            "constant_field_names": ["density", "g_c"],
        },
    }
    OmegaConf.save(OmegaConf.create(cfg), effective_config)

    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text("schema_version: 1\n", encoding="utf-8")
    manifest = {
        "effective_config_path": str(effective_config),
        "dataset_id": "unit_dataset",
        "schema_path": str(schema_path),
        "field_to_index_map": {"damage": 0, "density": 1, "g_c": 2},
        "variable_field_names": ["damage"],
        "constant_field_names": ["density", "g_c"],
    }
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return checkpoint_dir, manifest_path, effective_config


def test_export_model_bundle_copies_checkpoint_and_metadata(tmp_path: Path) -> None:
    checkpoint_dir, manifest_path, _ = _write_bundle_inputs(tmp_path)
    output_dir = tmp_path / "bundle"

    bundle = export_model_bundle(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        output_dir=output_dir,
    )

    assert bundle.root == output_dir.resolve()
    assert (output_dir / "checkpoint" / "metadata.pt").exists()
    assert (output_dir / "checkpoint" / "full_checkpoint.pt").exists()
    assert (output_dir / "walrus_tusk_manifest.yaml").exists()
    assert (output_dir / "effective_config.yaml").exists()
    assert (output_dir / "schema.yaml").exists()
    bundled_manifest = yaml.safe_load(
        (output_dir / "walrus_tusk_manifest.yaml").read_text(encoding="utf-8")
    )
    assert bundled_manifest["paths"]["effective_config"] == "effective_config.yaml"
    assert bundled_manifest["effective_config_path"] == "effective_config.yaml"
    assert bundled_manifest["latest_checkpoint_path"] == "checkpoint"
    assert bundled_manifest["schema_path"] == "schema.yaml"
    card = yaml.safe_load((output_dir / "model_card.yaml").read_text(encoding="utf-8"))
    assert card["format"] == "walrus_tusk_model_bundle"
    assert card["variable_field_names"] == ["damage"]


def test_walrus_predictor_export_bundle_delegates_to_artifact_export(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir, manifest_path, _ = _write_bundle_inputs(tmp_path)
    predictor = object.__new__(WalrusPredictor)
    predictor.checkpoint_path = checkpoint_dir
    predictor.manifest = {
        "manifest_path": str(manifest_path),
        "effective_config_path": str(tmp_path / "effective_config.yaml"),
    }
    calls = {}

    def fake_export_model_bundle(**kwargs):
        calls.update(kwargs)
        return "bundle"

    monkeypatch.setattr("walrus_tusk.core.predictor.export_model_bundle", fake_export_model_bundle)

    result = predictor.export_bundle(output_dir=tmp_path / "bundle", copy_checkpoint=False)

    assert result == "bundle"
    assert calls["checkpoint_path"] == checkpoint_dir
    assert calls["manifest_path"] == str(manifest_path)
    assert calls["output_dir"] == tmp_path / "bundle"
    assert calls["copy_checkpoint"] is False


def test_walrus_predictor_load_bundle_predicts_named_fields(tmp_path: Path) -> None:
    checkpoint_dir, manifest_path, _ = _write_bundle_inputs(tmp_path)
    bundle = export_model_bundle(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        output_dir=tmp_path / "bundle",
    )

    predictor = WalrusPredictor.load_bundle(bundle.root, device="cpu")
    input_fields = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4, 1)
    constant_fields = torch.ones(1, 4, 4, 2)

    result = predictor.predict(
        input_fields=input_fields,
        constant_fields=constant_fields,
        n_steps=2,
        return_fields=["damage"],
    )

    assert set(result.fields or {}) == {"damage"}
    damage = result.fields["damage"]
    assert damage.shape == (1, 2, 4, 4)
    torch.testing.assert_close(damage[:, 0], input_fields[:, -1, ..., 0])
    torch.testing.assert_close(damage[:, 1], input_fields[:, -1, ..., 0])


def test_walrus_predictor_from_checkpoint_predicts_prediction_sample(tmp_path: Path) -> None:
    checkpoint_dir, _manifest_path, effective_config = _write_bundle_inputs(tmp_path)
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=effective_config,
        device="cpu",
    )
    input_fields = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4, 1)
    sample = PredictionSample(
        input_fields=input_fields.numpy(),
        variable_field_names=("damage",),
        constant_field_names=("density", "g_c"),
        constant_fields=torch.ones(1, 4, 4, 2).numpy(),
        reference_fields={"damage": torch.zeros(1, 2, 4, 4).numpy()},
        n_steps=2,
        sample_index=4,
    )

    result = predictor.predict(sample, return_fields=["damage"])

    assert result.references is not None
    assert set(result.references) == {"damage"}
    assert result.metadata == {"sample_index": 4, "sample_id": None, "n_steps": 2}
    assert set(result.fields or {}) == {"damage"}
    torch.testing.assert_close(result.fields["damage"][:, 0], input_fields[:, -1, ..., 0])


def test_walrus_predictor_preserves_prediction_sample_start_step_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_dir, _manifest_path, effective_config = _write_bundle_inputs(tmp_path)
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=effective_config,
        device="cpu",
    )
    input_fields = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4, 1)
    sample = PredictionSample(
        input_fields=input_fields.numpy(),
        variable_field_names=("damage",),
        constant_field_names=("density", "g_c"),
        constant_fields=torch.ones(1, 4, 4, 2).numpy(),
        reference_fields={"damage": torch.zeros(1, 2, 4, 4).numpy()},
        n_steps=2,
        start_step=7,
    )

    result = predictor.predict(sample, return_fields=["damage"])

    assert result.metadata is not None
    assert result.metadata["start_step"] == 7


def test_walrus_predictor_batches_prediction_sample_boundary_conditions(tmp_path: Path) -> None:
    checkpoint_dir, _manifest_path, effective_config = _write_bundle_inputs(tmp_path)
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=effective_config,
        device="cpu",
    )
    input_fields = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4, 1)
    sample = PredictionSample(
        input_fields=input_fields.numpy(),
        variable_field_names=("damage",),
        constant_field_names=("density", "g_c"),
        constant_fields=torch.ones(1, 4, 4, 2).numpy(),
        boundary_conditions=torch.tensor([1, 1]).numpy(),
        n_steps=2,
    )

    result = predictor.predict(sample, return_fields=["damage"])

    assert set(result.fields or {}) == {"damage"}

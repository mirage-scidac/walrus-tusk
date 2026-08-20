from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

from walrus_tusk.cli import finetune as finetune_mod
from walrus_tusk.cli.render_config import render_config
from walrus_tusk.cli.finetune import run_finetune
import walrus_tusk.api as api_mod
from walrus_tusk.core.rendering import render_walrus_config


DATASET_ID = "thermal_demo_v1"
WALRUS_FIELD_MAP = Path("walrus/walrus/configs/data/field_index_map_override/full_well_field_index.yaml")
TEST_DATA_ROOT = Path(__file__).resolve().parents[2] / "src" / "tests" / "data"


def _write_hdf5_sample(path: Path, n_steps: int = 6) -> None:
    h5py = import_module("h5py")

    thermal_marker = np.random.rand(n_steps, 4, 4, 2).astype(np.float32)
    spatial_shape = thermal_marker.shape[1:]
    spatial_dim_names = ["x", "y", "z"]
    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = DATASET_ID
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = 3
        f.attrs["n_trajectories"] = 1
        f.attrs["simulation_parameters"] = ["density", "source_scalar"]
        f.attrs["density"] = 0.5
        f.attrs["source_scalar"] = 2.0

        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = spatial_dim_names
        time_dset = dims.create_dataset("time", data=np.arange(n_steps, dtype=np.float32))
        time_dset.attrs["time_varying"] = True
        time_dset.attrs["sample_varying"] = False
        for i, dim_name in enumerate(spatial_dim_names):
            dset = dims.create_dataset(dim_name, data=np.linspace(0, 1, spatial_shape[i]))
            dset.attrs["time_varying"] = False
            dset.attrs["sample_varying"] = False

        boundaries = f.create_group("boundary_conditions")
        for i, dim_name in enumerate(spatial_dim_names):
            bc = boundaries.create_group(f"{dim_name}_open")
            bc.create_dataset("mask", data=np.ones(spatial_shape[i], dtype=np.int8))
            bc.attrs["bc_type"] = "OPEN"
            bc.attrs["associated_dims"] = [dim_name]
            bc.attrs["associated_fields"] = []
            bc.attrs["sample_varying"] = False
            bc.attrs["time_varying"] = False

        scalars = f.create_group("scalars")
        scalars.attrs["field_names"] = ["density", "source_scalar"]
        for name, value in {"density": 0.5, "source_scalar": 2.0}.items():
            scalar = scalars.create_dataset(name, data=value)
            scalar.attrs["sample_varying"] = False
            scalar.attrs["time_varying"] = False

        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = ["thermal_marker", "density", "source_scalar"]
        temp = t0.create_dataset("thermal_marker", data=thermal_marker[None, ...], dtype=np.float32)
        temp.attrs["dim_varying"] = np.ones(3, dtype=bool)
        temp.attrs["sample_varying"] = True
        temp.attrs["time_varying"] = True
        for name, value in {"density": 0.5, "source_scalar": 2.0}.items():
            field = t0.create_dataset(name, data=np.full(spatial_shape, value, dtype=np.float32))
            field.attrs["dim_varying"] = np.ones(3, dtype=bool)
            field.attrs["sample_varying"] = False
            field.attrs["time_varying"] = False
        f.create_group("t1_fields").attrs["field_names"] = []
        f.create_group("t2_fields").attrs["field_names"] = []


def _build_cache_fixture(root: Path | None = None, n_steps: int = 6) -> Path:
    data_root = TEST_DATA_ROOT if root is None else root
    converted = data_root / "cache" / DATASET_ID
    train_dir = converted / "data" / "train"
    valid_dir = converted / "data" / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)
    _write_hdf5_sample(train_dir / "sample_0000000.hdf5", n_steps=n_steps)
    _write_hdf5_sample(valid_dir / "sample_0000001.hdf5", n_steps=n_steps)
    return converted.parent


def _write_user_config(tmp_path: Path, cache_root: Path) -> Path:
    schema_path = tmp_path / "thermal_schema.yaml"
    schema_path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "appended_fields:",
                "  thermal_marker: 67",
                "  source_scalar: 68",
                "variable_field_names:",
                "  - thermal_marker",
                "constant_field_names:",
                "  - density",
                "  - source_scalar",
            ]
        ),
        encoding="utf-8",
    )
    cfg = {
        "base_config": "walrus_local_tiny",
        "experiment": {"name": "unit_test_walrus", "output_dir": str(tmp_path / "outputs")},
        "dataset": {
            "dataset_id": DATASET_ID,
            "local_cache_dir": str(cache_root),
            "channel_metadata": {
                "schema_path": str(schema_path),
            },
        },
        "model": {},
        "training": {
            "n_steps_input": 3,
            "n_steps_output": 1,
            "batch_size": 1,
            "grad_acc_steps": 1,
            "learning_rate": 1e-3,
            "max_epochs": 1,
        },
        "runtime": {"distribution": "local", "num_workers": 0, "wandb": False},
    }
    cfg_path = tmp_path / "finetune.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_run_finetune_dry_run_writes_artifact_contract(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)

    result = run_finetune(config_path=cfg_path, max_train_steps=1, dry_run=True)

    assert result["dry_run"] is True
    assert Path(result["effective_config_path"]).exists()
    assert Path(result["restart_config_path"]).exists()
    assert Path(result["manifest_path"]).exists()
    effective_cfg = yaml.safe_load(Path(result["effective_config_path"]).read_text(encoding="utf-8"))
    assert effective_cfg["data"]["field_index_map_override"]["thermal_marker"] == 67
    assert effective_cfg["data"]["variable_field_names"] == ["thermal_marker"]
    assert effective_cfg["walrus_tusk"]["variable_field_names"] == ["thermal_marker"]
    assert "field_to_index_map" not in effective_cfg["walrus_tusk"]
    manifest_payload = yaml.safe_load(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_payload["field_to_index_map"]["thermal_marker"] == 67
    report_payload = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
    assert report_payload["model_backend"] == "walrus"
    assert report_payload["field_to_index_map"]["thermal_marker"] == 67


def test_run_finetune_dispatches_to_walrus_training(tmp_path: Path, monkeypatch) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    calls: dict[str, object] = {}

    def fake_training(**kwargs):
        calls["kwargs"] = kwargs
        return {"model_backend": "walrus", "checkpoint_path": "mock"}

    monkeypatch.setattr(finetune_mod, "run_walrus_training", fake_training)

    result = run_finetune(config_path=cfg_path, max_train_steps=1)

    assert result["model_backend"] == "walrus"
    kwargs = cast(dict[str, Any], calls["kwargs"])
    assert kwargs["resolved"].base_config_name == "walrus_local_tiny"
    assert kwargs["walrus_cfg"].data.module_parameters.max_samples == 1


def test_render_config_derives_max_samples_from_train_dataset_when_omitted(
    tmp_path: Path,
    capsys,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.data.module_parameters.max_samples == 3
    assert rendered.adapter_metadata["train_dataset_length"] == 3
    assert rendered.adapter_metadata["resolved_max_samples"] == 3
    assert rendered.adapter_metadata["max_samples_source"] == "auto_train_dataset_length"
    output = capsys.readouterr().out
    assert "YAML training.max_training_samples omitted" in output
    assert "train_dataset_length: 3 Walrus train windows" in output
    assert "resolved max_samples: 3" in output


def test_render_config_propagates_dt_stride_to_actual_datamodule(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture(n_steps=10)
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["min_dt_stride"] = 2
    cfg["training"]["max_dt_stride"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )
    module_parameters = rendered.walrus_cfg.data.module_parameters

    assert module_parameters.min_dt_stride == 2
    assert module_parameters.max_dt_stride == 2
    datamodule = import_module("hydra.utils").instantiate(
        module_parameters,
        world_size=1,
        rank=0,
        data_workers=0,
        well_base_path=rendered.walrus_cfg.data.well_base_path,
        field_index_map_override=rendered.walrus_cfg.data.field_index_map_override,
        transform=rendered.walrus_cfg.data.get("transform", None),
    )
    assert len(datamodule.train_dataset) == rendered.adapter_metadata["train_dataset_length"]


def test_render_config_propagates_use_normalization_to_datamodule(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["use_normalization"] = True
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.data.module_parameters.use_normalization is True


def test_render_config_respects_explicit_training_max_samples(
    tmp_path: Path,
    capsys,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["max_training_samples"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.data.module_parameters.max_samples == 2
    assert rendered.adapter_metadata["train_dataset_length"] is None
    assert rendered.adapter_metadata["resolved_max_samples"] == 2
    assert rendered.adapter_metadata["max_samples_source"] == "training.max_training_samples"
    output = capsys.readouterr().out
    assert "YAML training.max_training_samples overrides auto dataset sizing: 2" in output
    assert "train_dataset_length: not loaded" in output


def test_render_config_accepts_legacy_training_max_samples_alias(
    tmp_path: Path,
    capsys,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["max_samples"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.data.module_parameters.max_samples == 2
    assert rendered.adapter_metadata["max_samples_source"] == "training.max_samples"
    output = capsys.readouterr().out
    assert "train_dataset_length: not loaded" in output


def test_render_config_prints_max_train_steps_resolution(
    tmp_path: Path,
    capsys,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)

    rendered = render_walrus_config(
        config_path=cfg_path,
        max_train_steps=2,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.data.module_parameters.max_samples == 2
    assert rendered.adapter_metadata["max_samples_source"] == "cli_max_train_steps"
    output = capsys.readouterr().out
    assert "max_train_steps override: 2 steps x batch_size 1 = max_samples 2" in output
    assert "trainer max_epoch will be forced to 1" in output


def test_render_config_propagates_valid_and_test_sample_limits(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["max_valid_samples"] = 2
    cfg["training"]["max_test_samples"] = 1
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    dataset_kws = rendered.walrus_cfg.data.module_parameters.dataset_kws
    assert dataset_kws["train"][DATASET_ID]["batch_size"] == 1
    assert dataset_kws["val"][DATASET_ID]["restrict_num_samples"] == 2
    assert dataset_kws["rollout_val"][DATASET_ID]["restrict_num_samples"] == 2
    assert dataset_kws["test"][DATASET_ID]["restrict_num_samples"] == 1
    assert dataset_kws["rollout_test"][DATASET_ID]["restrict_num_samples"] == 1
    assert rendered.adapter_metadata["max_valid_samples"] == 2
    assert rendered.adapter_metadata["max_test_samples"] == 1


def test_render_config_writes_effective_config_and_optional_copy(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    extra_output = tmp_path / "rendered_effective.yaml"

    result = render_config(
        config_path=cfg_path,
        distribution="ddp",
        max_train_steps=2,
        output=extra_output,
    )

    assert Path(result["effective_config_path"]).exists()
    assert extra_output.exists()
    effective_cfg = yaml.safe_load(Path(result["effective_config_path"]).read_text(encoding="utf-8"))
    extra_cfg = yaml.safe_load(extra_output.read_text(encoding="utf-8"))
    assert effective_cfg == extra_cfg
    assert effective_cfg["distribution"]["distribution_type"] == "ddp"
    assert effective_cfg["data"]["module_parameters"]["max_samples"] == 2
    assert effective_cfg["walrus_tusk"]["source_experiment_config_path"] == str(cfg_path.resolve())
    assert effective_cfg["walrus_tusk"]["config_generation_mode"] == "walrus_tusk_adapter_v1"
    manifest_payload = yaml.safe_load(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_payload["paths"]["effective_walrus_config"] == "effective_config.yaml"
    assert manifest_payload["effective_walrus_config_path"] == "effective_config.yaml"


def test_rendered_config_precedence_keeps_low_level_overrides_until_adapter_writes(tmp_path: Path) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["learning_rate"] = 1.0e-3
    cfg["walrus_overrides"] = {
        "optimizer": {"lr": 0.5},
        "trainer": {"clip_gradient": 1.25},
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.optimizer.lr == 1.0e-3
    assert rendered.walrus_cfg.trainer.clip_gradient == 1.25


def test_render_config_enables_prediction_dumps_when_pipeline_visuals_requested(
    tmp_path: Path,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["base_config"] = "extended_config"
    cfg["pipeline"] = {"generate_rollout_visuals_after_train": True}
    cfg["walrus_overrides"] = {"trainer": {"dump_prediction_to_disk": False}}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rendered = render_walrus_config(
        config_path=cfg_path,
        write_artifacts=False,
    )

    assert rendered.walrus_cfg.trainer.dump_prediction_to_disk is True


def test_run_finetune_runs_post_train_rollout_visualizations_when_requested(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache_root = _build_cache_fixture()
    cfg_path = _write_user_config(tmp_path, cache_root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["pipeline"] = {
        "run_post_train_rollout": True,
        "generate_rollout_visuals_after_train": True,
        "rollout_visualization_format": "mp4",
        "visualization_field": "thermal_marker",
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    calls: dict[str, Any] = {}

    def fake_training(**kwargs):
        calls["training"] = kwargs
        return {
            "model_backend": "walrus",
            "checkpoint_path": "mock_checkpoint",
            "manifest_path": "mock_manifest",
        }

    def fake_rollout(**kwargs):
        calls["rollout"] = kwargs
        return {"output_dir": str(tmp_path / "rollout")}

    def fake_render(**kwargs):
        calls["render"] = kwargs
        return True

    monkeypatch.setattr(finetune_mod, "run_walrus_training", fake_training)
    monkeypatch.setattr(finetune_mod, "run_rollout", fake_rollout)
    monkeypatch.setattr(finetune_mod, "_render_walrus_dump_visualizations", fake_render)

    result = run_finetune(config_path=cfg_path, max_train_steps=1)

    assert "rollout" in calls
    assert calls["rollout"]["checkpoint_path_override"] == "mock_checkpoint"
    assert calls["rollout"]["manifest_path_override"] == "mock_manifest"
    assert calls["render"]["visualization_formats"] == {"mp4"}
    assert calls["render"]["visualization_field"] == "thermal_marker"
    assert result["output_dir"] == str(tmp_path / "rollout")


def test_walrus_dump_visualization_uses_effective_config_field_channel(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    effective_config_path = tmp_path / "effective_config.yaml"
    effective_config_path.write_text(
        yaml.safe_dump({"walrus_tusk": {"variable_field_names": ["huss", "sic", "sit"]}}),
        encoding="utf-8",
    )
    manifest_path.write_text(
        yaml.safe_dump({"effective_config_path": str(effective_config_path)}),
        encoding="utf-8",
    )
    dump_dir = tmp_path / "rollout" / "viz" / "valid" / "full_trajectory_dumps"
    dump_dir.mkdir(parents=True)
    ypred_path = dump_dir / "ypred_dataset_valid_epoch1_rank0_0.npy"
    yref_path = dump_dir / "yref_dataset_valid_epoch1_rank0_0.npy"
    ypred_path.write_bytes(b"")
    yref_path.write_bytes(b"")
    calls: dict[str, Any] = {}

    def fake_render_rollout_video(**kwargs):
        calls["render_rollout_video"] = kwargs
        kwargs["output_path"].write_bytes(b"ok")
        return kwargs["output_path"]

    monkeypatch.setattr(api_mod, "render_rollout_video", fake_render_rollout_video)

    rendered = finetune_mod._render_walrus_dump_visualizations(
        rollout_result={
            "manifest_path": str(manifest_path),
            "output_dir": str(tmp_path / "rollout"),
        },
        visualization_formats={"mp4"},
        visualization_field="sic",
    )

    assert rendered is True
    assert calls["render_rollout_video"]["channel_index"] == 1
    assert calls["render_rollout_video"]["output_path"].name.endswith("_sic_comparison.mp4")


def test_walrus_dump_visualization_uses_manifest_field_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    effective_config_path = tmp_path / "effective_config.yaml"
    effective_config_path.write_text(
        yaml.safe_dump({"walrus_tusk": {"variable_field_names": ["huss", "rhus", "sit", "sic"]}}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": str(effective_config_path),
                "variable_field_names": ["huss", "rhus", "sic", "sit"],
            }
        ),
        encoding="utf-8",
    )
    dump_dir = tmp_path / "rollout" / "viz" / "valid" / "full_trajectory_dumps"
    dump_dir.mkdir(parents=True)
    ypred_path = dump_dir / "ypred_dataset_valid_epoch1_rank0_0.npy"
    yref_path = dump_dir / "yref_dataset_valid_epoch1_rank0_0.npy"
    ypred_path.write_bytes(b"")
    yref_path.write_bytes(b"")
    calls: dict[str, Any] = {}

    def fake_render_rollout_video(**kwargs):
        calls["render_rollout_video"] = kwargs
        kwargs["output_path"].write_bytes(b"ok")
        return kwargs["output_path"]

    monkeypatch.setattr(api_mod, "render_rollout_video", fake_render_rollout_video)

    rendered = finetune_mod._render_walrus_dump_visualizations(
        rollout_result={
            "manifest_path": str(manifest_path),
            "output_dir": str(tmp_path / "rollout"),
        },
        visualization_formats={"mp4"},
        visualization_field="sic",
    )

    assert rendered is True
    assert calls["render_rollout_video"]["channel_index"] == 2

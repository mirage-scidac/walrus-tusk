from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch
import yaml

from walrus_tusk.core import rollout_runner as runner_mod
from walrus_tusk.core.rollout_runner import rollout


def _write_effective_config(path: Path, *, wandb: bool = False) -> None:
    cfg = {
        "validation_mode": False,
        "finetune": True,
        "folder_override": "",
        "checkpoint_override": "",
        "config_override": "",
        "auto_resume": False,
        "frozen_components": [],
        "name": "unit",
        "experiment_dir": str(path.parent),
        "logger": {"wandb": wandb, "wandb_project_name": "unit_project"},
        "distribution": {"distribution_type": "local", "local_size": 1},
        "checkpoint": {
            "_target_": "walrus.trainer.checkpoints.CheckPointer",
            "save_dir": str(path.parent / "checkpoints"),
            "load_checkpoint_path": None,
            "coalesced_checkpoint_path": None,
        },
        "trainer": {"max_rollout_steps": 4, "grad_acc_steps": 1},
        "data": {
            "wandb_data_name": "unit_dataset",
            "well_base_path": "",
            "module_parameters": {
                "max_rollout_steps": 4,
                "batch_size": 1,
                "well_dataset_info": {"unit_dataset": {"path": "/original/dataset"}},
            },
        },
    }
    OmegaConf.save(OmegaConf.create(cfg), path)


def _write_checkpoint_dir(root: Path) -> Path:
    checkpoint_dir = root / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
    return checkpoint_dir


def _write_manifest(path: Path, effective_config: Path, *, experiment_dir: Path | None = None) -> None:
    payload = {"effective_config_path": str(effective_config)}
    if experiment_dir is not None:
        payload["experiment_dir"] = str(experiment_dir)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def test_rollout_uses_manifest_and_walrus_validation(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("args", args),
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
        output_dir=tmp_path / "rollout",
        max_rollout_steps=2,
    )

    walrus_cfg = calls["args"][0]
    assert result["max_rollout_steps"] == 2
    assert walrus_cfg.validation_mode is True
    assert walrus_cfg.finetune is False
    assert walrus_cfg.trainer.max_rollout_steps == 2


def test_rollout_recovers_effective_config_from_moved_sidecar_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path / "experiment")
    effective_config = tmp_path / "experiment" / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": "/old/location/effective_config.yaml",
                "experiment_dir": "../..",
            }
        ),
        encoding="utf-8",
    )
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    expected_output_dir = tmp_path / "experiment" / "rollout" / "unit_dataset_sample_20260822_010203"
    monkeypatch.setattr(runner_mod, "datetime", type("FrozenDateTime", (), {"now": staticmethod(lambda: __import__("datetime").datetime(2026, 8, 22, 1, 2, 3))}))
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(expected_output_dir),
            str(expected_output_dir / "checkpoints"),
            str(expected_output_dir / "artifacts"),
            str(expected_output_dir / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("args", args),
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        dataset_path=dataset_path,
    )

    assert result["effective_config_path"] == str(effective_config.resolve())
    assert result["output_dir"] == str(expected_output_dir.resolve())
    assert calls["args"][0].folder_override == str(expected_output_dir.resolve())
    assert calls["args"][0].finetune is False


def test_rollout_can_render_visualizations_from_new_rollout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": str(effective_config),
                "experiment_dir": str(tmp_path),
                "variable_field_names": ["thermal_marker"],
            }
        ),
        encoding="utf-8",
    )
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )

    def fake_train(*args, **kwargs):
        calls["train_args"] = args

    ypred_path = tmp_path / "rollout" / "viz" / "valid" / "full_trajectory_dumps" / "ypred_1.npy"
    rendered_path = ypred_path.with_name("ypred_1_thermal_marker_comparison.gif")

    def fake_render_rollout_visuals(**kwargs):
        calls["render_rollout_visuals"] = kwargs
        return [rendered_path]

    monkeypatch.setattr(runner_mod.walrus_train_module, "train", fake_train)
    monkeypatch.setattr(runner_mod, "render_rollout_visuals", fake_render_rollout_visuals)

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
        output_dir=tmp_path / "rollout",
        generate_visualizations=True,
        visualization_formats={"gif"},
        visualization_field="thermal_marker",
    )

    walrus_cfg = calls["train_args"][0]
    assert walrus_cfg.trainer.dump_prediction_to_disk is True
    assert calls["render_rollout_visuals"]["manifest"]["variable_field_names"] == ["thermal_marker"]
    assert calls["render_rollout_visuals"]["visualization_formats"] == {"gif"}
    assert calls["render_rollout_visuals"]["visualization_field"] == "thermal_marker"
    assert result["visualization_paths"] == [str(rendered_path)]


def test_rollout_applies_dataset_path_overrides(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_path = tmp_path / "custom_dataset.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    well_base_path = tmp_path / "well_root"
    well_base_path.mkdir()
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("train_args", args),
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
        dataset_id="custom_dataset",
        well_base_path=well_base_path,
    )

    walrus_cfg = calls["train_args"][0]
    assert walrus_cfg.data.wandb_data_name == "custom_dataset"
    assert walrus_cfg.data.well_base_path == str(well_base_path.resolve())
    assert walrus_cfg.data.module_parameters.well_dataset_info["custom_dataset"]["path"] == str(dataset_path.resolve())
    assert result["dataset_id"] == "custom_dataset"
    assert result["dataset_path"] == str(dataset_path.resolve())
    assert result["well_base_path"] == str(well_base_path.resolve())
    assert Path(result["resolved_dataset_root"]).is_dir()
    assert walrus_cfg.data.module_parameters.well_dataset_info["custom_dataset"]["path"] == result["resolved_dataset_root"]


def test_rollout_materializes_single_hdf5_for_all_splits(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_path = tmp_path / "custom_dataset.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("train_args", args),
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
        dataset_id="custom_dataset",
        output_dir=tmp_path / "rollout",
    )

    resolved_root = Path(result["resolved_dataset_root"])
    walrus_cfg = calls["train_args"][0]
    assert resolved_root.is_dir()
    assert (resolved_root / "data" / "train" / dataset_path.name).exists()
    assert (resolved_root / "data" / "valid" / dataset_path.name).exists()
    assert (resolved_root / "data" / "test" / dataset_path.name).exists()
    assert walrus_cfg.data.module_parameters.well_dataset_info["custom_dataset"]["path"] == str(
        resolved_root.resolve()
    )


def test_rollout_materializes_plain_hdf5_directory_for_all_splits(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_dir = tmp_path / "custom_dir"
    dataset_dir.mkdir()
    first = dataset_dir / "sample_a.h5"
    second = dataset_dir / "sample_b.hdf5"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("train_args", args),
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_dir,
        dataset_id="custom_dataset",
        output_dir=tmp_path / "rollout",
    )

    resolved_root = Path(result["resolved_dataset_root"])
    walrus_cfg = calls["train_args"][0]
    assert resolved_root.is_dir()
    for split in ("train", "valid", "test"):
        assert (resolved_root / "data" / split / first.name).exists()
        assert (resolved_root / "data" / split / second.name).exists()
    assert walrus_cfg.data.module_parameters.well_dataset_info["custom_dataset"]["path"] == str(
        resolved_root.resolve()
    )


def test_link_or_copy_file_is_noop_when_destination_already_points_to_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.h5"
    source.write_text("placeholder", encoding="utf-8")
    destination = tmp_path / "nested" / "sample.h5"
    destination.parent.mkdir(parents=True)
    destination.symlink_to(source)

    runner_mod._link_or_copy_file(source, destination)

    assert destination.is_symlink()
    assert destination.resolve() == source.resolve()


def test_rollout_requires_manifest_for_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")

    with pytest.raises(ValueError, match="walrus_tusk_manifest"):
        rollout(checkpoint_path=checkpoint_dir, dataset_path=dataset_path)


def test_rollout_requires_valid_checkpoint_path(tmp_path: Path) -> None:
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint_path must be a Walrus checkpoint directory"):
        rollout(checkpoint_path=tmp_path / "missing", dataset_path=dataset_path)


def test_rollout_rejects_incomplete_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="metadata.pt"):
        rollout(checkpoint_path=checkpoint_dir, dataset_path=dataset_path)


def test_rollout_accepts_full_checkpoint_payload_path(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    full_checkpoint_path = checkpoint_dir / "full_checkpoint.pt"
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.setdefault("train_args", args),
    )

    result = rollout(
        checkpoint_path=full_checkpoint_path,
        dataset_path=dataset_path,
    )

    assert result["checkpoint_path"] == str(checkpoint_dir.resolve())
    assert calls["train_args"][0].checkpoint.load_checkpoint_path == str(checkpoint_dir.resolve())


def test_rollout_initializes_wandb_when_enabled(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config, wandb=True)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")
    calls: list[str] = []

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "rollout"),
            str(tmp_path / "rollout" / "checkpoints"),
            str(tmp_path / "rollout" / "artifacts"),
            str(tmp_path / "rollout" / "viz"),
            {},
        ),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module.wandb,
        "init",
        lambda **kwargs: calls.append(f"init:{kwargs['project']}:{kwargs['group']}"),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module.wandb,
        "finish",
        lambda: calls.append("finish"),
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: calls.append("train"),
    )

    rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
    )

    assert calls == ["init:unit_project:unit_dataset", "train", "finish"]


def test_rollout_creates_distinct_default_output_dir_per_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = _write_checkpoint_dir(tmp_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    _write_manifest(manifest_path, effective_config, experiment_dir=tmp_path)
    dataset_path = tmp_path / "sample.h5"
    dataset_path.write_text("placeholder", encoding="utf-8")

    first_dir = tmp_path / "rollout" / "unit_dataset_sample_20260822_030405"
    second_dir = tmp_path / "rollout" / "unit_dataset_sample_20260822_030405_01"
    first_dir.mkdir(parents=True)
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(
        runner_mod,
        "datetime",
        type("FrozenDateTime", (), {"now": staticmethod(lambda: __import__("datetime").datetime(2026, 8, 22, 3, 4, 5))}),
    )
    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)

    def fake_configure_experiment(cfg, rank, is_distributed):
        calls.append(("configure_experiment", cfg.folder_override))
        return (
            cfg,
            "unit",
            cfg.folder_override,
            str(Path(cfg.folder_override) / "checkpoints"),
            str(Path(cfg.folder_override) / "artifacts"),
            str(Path(cfg.folder_override) / "viz"),
            {},
        )

    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        fake_configure_experiment,
    )
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "train",
        lambda *args, **kwargs: None,
    )

    result = rollout(
        checkpoint_path=checkpoint_dir,
        manifest_path=manifest_path,
        dataset_path=dataset_path,
    )

    assert result["output_dir"] == str(second_dir.resolve())
    assert calls == [("configure_experiment", str(second_dir.resolve()))]

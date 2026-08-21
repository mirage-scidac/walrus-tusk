from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch
import yaml

from walrus_tusk.cli.run_rollout import run_rollout
from walrus_tusk.core import rollout_runner as runner_mod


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
            "module_parameters": {"max_rollout_steps": 4, "batch_size": 1},
        },
    }
    OmegaConf.save(OmegaConf.create(cfg), path)


def test_run_rollout_uses_manifest_and_walrus_validation(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": str(effective_config),
                "experiment_dir": str(tmp_path),
                "field_to_index_map": {"thermal_marker": 67, "density": 28, "source_scalar": 68},
                "variable_field_names": ["thermal_marker"],
                "constant_field_names": ["density", "source_scalar"],
            }
        ),
        encoding="utf-8",
    )
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump(
            {
                "inference": {
                    "checkpoint_path": str(checkpoint_dir),
                    "manifest_path": str(manifest_path),
                    "output_dir": str(tmp_path / "rollout"),
                    "max_rollout_steps": 2,
                }
            }
        ),
        encoding="utf-8",
    )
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
        calls["args"] = args

    monkeypatch.setattr(runner_mod.walrus_train_module, "train", fake_train)

    result = run_rollout(config_path=rollout_cfg)

    assert result["max_rollout_steps"] == 2
    walrus_cfg = calls["args"][0]
    assert walrus_cfg.validation_mode is True
    assert walrus_cfg.trainer.max_rollout_steps == 2


def test_run_rollout_recovers_effective_config_from_moved_sidecar_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = tmp_path / "experiment" / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
    effective_config = tmp_path / "experiment" / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": "/old/location/effective_config.yaml",
                "experiment_dir": "../..",
                "variable_field_names": ["thermal_marker"],
            }
        ),
        encoding="utf-8",
    )
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump({"inference": {"checkpoint_path": str(checkpoint_dir)}}),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    monkeypatch.setattr(runner_mod.walrus_train_module, "configure_distribution", lambda cfg: None)
    monkeypatch.setattr(
        runner_mod.walrus_train_module,
        "configure_experiment",
        lambda cfg, rank, is_distributed: (
            cfg,
            "unit",
            str(tmp_path / "experiment" / "rollout"),
            str(tmp_path / "experiment" / "rollout" / "checkpoints"),
            str(tmp_path / "experiment" / "rollout" / "artifacts"),
            str(tmp_path / "experiment" / "rollout" / "viz"),
            {},
        ),
    )

    def fake_train(*args, **kwargs):
        calls["args"] = args

    monkeypatch.setattr(runner_mod.walrus_train_module, "train", fake_train)

    result = run_rollout(config_path=rollout_cfg)

    assert result["effective_config_path"] == str(effective_config.resolve())
    assert result["output_dir"] == str((tmp_path / "experiment" / "rollout").resolve())
    assert calls["args"][0].folder_override == str((tmp_path / "experiment" / "rollout").resolve())


def test_run_rollout_can_render_visualizations_from_new_rollout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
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
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump(
            {
                "inference": {
                    "checkpoint_path": str(checkpoint_dir),
                    "manifest_path": str(manifest_path),
                    "output_dir": str(tmp_path / "rollout"),
                    "generate_rollout_visuals": True,
                    "rollout_visualization_format": "gif",
                    "visualization_field": "thermal_marker",
                }
            }
        ),
        encoding="utf-8",
    )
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
    monkeypatch.setattr(
        runner_mod,
        "render_rollout_visuals",
        fake_render_rollout_visuals,
    )

    result = run_rollout(config_path=rollout_cfg)

    walrus_cfg = calls["train_args"][0]
    assert walrus_cfg.trainer.dump_prediction_to_disk is True
    assert calls["render_rollout_visuals"]["manifest"]["variable_field_names"] == [
        "thermal_marker"
    ]
    assert calls["render_rollout_visuals"]["visualization_formats"] == {"gif"}
    assert calls["render_rollout_visuals"]["visualization_field"] == "thermal_marker"
    assert result["visualization_paths"] == [str(rendered_path)]


def test_run_rollout_requires_manifest_for_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump({"inference": {"checkpoint_path": str(checkpoint_dir)}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="walrus_tusk_manifest"):
        run_rollout(config_path=rollout_cfg)


def test_run_rollout_requires_existing_checkpoint_path(tmp_path: Path) -> None:
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump({"inference": {"checkpoint_path": str(tmp_path / "missing")}}),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Rollout checkpoint path"):
        run_rollout(config_path=rollout_cfg)


def test_run_rollout_rejects_incomplete_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"effective_config_path": str(effective_config)}),
        encoding="utf-8",
    )
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump({"inference": {"checkpoint_path": str(checkpoint_dir)}}),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="metadata.pt"):
        run_rollout(config_path=rollout_cfg)


def test_run_rollout_accepts_full_checkpoint_payload_path(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    full_checkpoint_path = checkpoint_dir / "full_checkpoint.pt"
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, full_checkpoint_path)
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config)
    manifest_path = checkpoint_dir / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"effective_config_path": str(effective_config)}),
        encoding="utf-8",
    )
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump({"inference": {"checkpoint_path": str(full_checkpoint_path)}}),
        encoding="utf-8",
    )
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

    result = run_rollout(config_path=rollout_cfg)

    assert result["checkpoint_path"] == str(checkpoint_dir.resolve())
    assert calls["train_args"][0].checkpoint.load_checkpoint_path == str(checkpoint_dir.resolve())


def test_run_rollout_initializes_wandb_when_enabled(tmp_path: Path, monkeypatch) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    torch.save({"epoch": 1}, checkpoint_dir / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint_dir / "full_checkpoint.pt")
    effective_config = tmp_path / "effective_config.yaml"
    _write_effective_config(effective_config, wandb=True)
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "effective_config_path": str(effective_config),
                "experiment_dir": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    rollout_cfg = tmp_path / "rollout.yaml"
    rollout_cfg.write_text(
        yaml.safe_dump(
            {
                "inference": {
                    "checkpoint_path": str(checkpoint_dir),
                    "manifest_path": str(manifest_path),
                }
            }
        ),
        encoding="utf-8",
    )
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

    run_rollout(config_path=rollout_cfg)

    assert calls == ["init:unit_project:unit_dataset", "train", "finish"]

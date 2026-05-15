from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from walrus_tusk.phase_field.cli import finetune as phase_pipeline


def test_phase_field_pipeline_reads_orchestration_from_config(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": {
                    "dry_run": True,
                    "run_post_train_rollout": False,
                    "generate_rollout_visuals_after_train": False,
                }
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    def fake_finetune(**kwargs):
        calls["finetune"] = kwargs
        return {"checkpoint_path": "mock", "manifest_path": "mock-manifest"}

    def fake_rollout(**kwargs):
        calls["rollout"] = kwargs
        return {"output_dir": "rollout"}

    monkeypatch.setattr(phase_pipeline, "run_finetune", fake_finetune)
    monkeypatch.setattr(phase_pipeline, "run_rollout", fake_rollout)

    result = phase_pipeline.run_finetune_rollout_visualize(config_path=cfg_path)

    assert result["checkpoint_path"] == "mock"
    assert calls["finetune"]["dry_run"] is True
    assert "rollout" not in calls


def test_phase_field_pipeline_uses_inference_max_rollout_steps(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": {
                    "run_post_train_rollout": True,
                    "generate_rollout_visuals_after_train": False,
                },
                "inference": {"max_rollout_steps": 7},
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    def fake_finetune(**kwargs):
        return {"checkpoint_path": "mock", "manifest_path": "mock-manifest"}

    def fake_rollout(**kwargs):
        calls["rollout"] = kwargs
        return {"output_dir": "rollout", "max_rollout_steps": 7}

    monkeypatch.setattr(phase_pipeline, "run_finetune", fake_finetune)
    monkeypatch.setattr(phase_pipeline, "run_rollout", fake_rollout)

    result = phase_pipeline.run_finetune_rollout_visualize(config_path=cfg_path)

    assert result["max_rollout_steps"] == 7
    assert calls["rollout"]["config_path"] == cfg_path
    assert calls["rollout"]["checkpoint_path_override"] == "mock"
    assert "max_rollout_steps_override" not in calls["rollout"]


def test_phase_field_pipeline_visualization_format_does_not_force_rollout(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": {
                    "run_post_train_rollout": False,
                    "rollout_visualization_format": "gif",
                }
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    def fake_finetune(**kwargs):
        calls["finetune"] = kwargs
        return {"checkpoint_path": "mock", "manifest_path": "mock-manifest"}

    def fake_rollout(**kwargs):
        calls["rollout"] = kwargs
        return {"output_dir": "rollout"}

    monkeypatch.setattr(phase_pipeline, "run_finetune", fake_finetune)
    monkeypatch.setattr(phase_pipeline, "run_rollout", fake_rollout)

    result = phase_pipeline.run_finetune_rollout_visualize(config_path=cfg_path)

    assert result["checkpoint_path"] == "mock"
    assert "rollout" not in calls


def test_rollout_visualization_format_precedes_legacy_flags() -> None:
    assert phase_pipeline._rollout_visualization_formats(
        {
            "rollout_visualization_format": "mp4",
            "make_gif_after_train": True,
        }
    ) == {"mp4"}
    assert phase_pipeline._rollout_visualization_formats(
        {"rollout_visualization_format": "both"}
    ) == {"gif", "mp4"}
    assert phase_pipeline._rollout_visualization_formats(
        {"make_gif_after_train": True}
    ) == {"gif"}


def test_phase_field_pipeline_renders_walrus_dump_when_output_npz_omitted(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {"dataset_id": "phase_field"},
                "pipeline": {
                    "run_post_train_rollout": True,
                    "generate_rollout_visuals_after_train": True,
                    "rollout_visualization_format": "mp4",
                    "visualization_field": "damage",
                },
                "inference": {"max_rollout_steps": 7},
            }
        ),
        encoding="utf-8",
    )
    rollout_output_dir = tmp_path / "rollout"
    dump_dir = rollout_output_dir / "viz" / "phase_field" / "full_trajectory_dumps"
    dump_dir.mkdir(parents=True)
    ypred = dump_dir / "ypred_phase_field_rollout_test_epoch101_rank0_0.npy"
    yref = dump_dir / "yref_phase_field_rollout_test_epoch101_rank0_0.npy"
    np.save(ypred, np.zeros((1, 2, 3, 4, 1), dtype=np.float32))
    np.save(yref, np.zeros((1, 2, 3, 4, 1), dtype=np.float32))

    calls: dict[str, object] = {}

    def fake_finetune(**kwargs):
        return {"checkpoint_path": "mock", "manifest_path": "mock-manifest"}

    def fake_rollout(**kwargs):
        return {"output_dir": str(rollout_output_dir), "max_rollout_steps": 7}

    def fake_render_video(**kwargs):
        calls["render_video"] = kwargs
        return kwargs["output_path"]

    monkeypatch.setattr(phase_pipeline, "run_finetune", fake_finetune)
    monkeypatch.setattr(phase_pipeline, "run_rollout", fake_rollout)
    monkeypatch.setattr(phase_pipeline, "render_video", fake_render_video)

    result = phase_pipeline.run_finetune_rollout_visualize(config_path=cfg_path)

    assert result["max_rollout_steps"] == 7
    assert calls["render_video"]["ypred_path"] == ypred.resolve()
    assert calls["render_video"]["yref_path"] == yref.resolve()
    assert str(calls["render_video"]["output_path"]).endswith("_damage_comparison.mp4")


def test_phase_field_pipeline_renders_training_rollout_dump_without_post_rollout(
    tmp_path: Path, monkeypatch
) -> None:
    experiment_dir = tmp_path / "experiment"
    dump_dir = experiment_dir / "viz" / "phase_field" / "full_trajectory_dumps"
    dump_dir.mkdir(parents=True)
    ypred = dump_dir / "ypred_phase_field_rollout_test_epoch1_rank0_0.npy"
    yref = dump_dir / "yref_phase_field_rollout_test_epoch1_rank0_0.npy"
    np.save(ypred, np.zeros((1, 2, 3, 4, 1), dtype=np.float32))
    np.save(yref, np.zeros((1, 2, 3, 4, 1), dtype=np.float32))

    manifest_path = experiment_dir / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"experiment_dir": str(experiment_dir)}),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": {
                    "run_post_train_rollout": False,
                    "generate_rollout_visuals_after_train": True,
                    "rollout_visualization_format": "mp4",
                    "visualization_field": "damage",
                }
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    def fake_finetune(**kwargs):
        return {"checkpoint_path": "mock", "manifest_path": str(manifest_path)}

    def fake_rollout(**kwargs):
        calls["rollout"] = kwargs
        return {"output_dir": "rollout"}

    def fake_render_video(**kwargs):
        calls["render_video"] = kwargs
        return kwargs["output_path"]

    monkeypatch.setattr(phase_pipeline, "run_finetune", fake_finetune)
    monkeypatch.setattr(phase_pipeline, "run_rollout", fake_rollout)
    monkeypatch.setattr(phase_pipeline, "render_video", fake_render_video)

    result = phase_pipeline.run_finetune_rollout_visualize(config_path=cfg_path)

    assert result["checkpoint_path"] == "mock"
    assert "rollout" not in calls
    assert calls["render_video"]["ypred_path"] == ypred.resolve()
    assert calls["render_video"]["yref_path"] == yref.resolve()


def test_run_post_train_rollout_legacy_alias() -> None:
    assert phase_pipeline._run_post_train_rollout({"run_post_train_rollout": False}) is False
    assert phase_pipeline._run_post_train_rollout({"run_rollout_after_train": False}) is False
    assert phase_pipeline._run_post_train_rollout(
        {
            "run_post_train_rollout": True,
            "run_rollout_after_train": False,
        }
    ) is True

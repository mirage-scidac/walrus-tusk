from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from walrus_tusk.cli import main as cli_main
from walrus_tusk.core.latent_events import EventSpec


def test_unified_cli_rollout_subcommand_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_rollout(**kwargs):
        calls.update(kwargs)
        return {"output_dir": "out"}

    monkeypatch.setattr(cli_main, "_maybe_relaunch_rollout_with_torchrun", lambda args: None)
    monkeypatch.setattr(cli_main, "rollout", fake_rollout)

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "rollout",
            "--checkpoint-path",
            "checkpoints/last",
            "--dataset-path",
            "dataset/sample.h5",
            "--generate-rollout-visuals",
            "--rollout-visualization-format",
            "mp4",
            "--visualization-field",
            "damage",
        ]
    )

    args.handler(args)

    assert calls["checkpoint_path"] == Path("checkpoints/last").resolve()
    assert calls["dataset_path"] == Path("dataset/sample.h5").resolve()
    assert calls["generate_visualizations"] is True
    assert calls["visualization_formats"] == {"mp4"}
    assert calls["visualization_field"] == "damage"


def test_unified_cli_extract_latents_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_extract_latents(**kwargs):
        calls.update(kwargs)
        return {"output_path": "latents.npz", "num_rows": 2}

    monkeypatch.setattr(cli_main, "extract_latents", fake_extract_latents)

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "extract-latents",
            "--checkpoint-path",
            "checkpoints/last",
            "--effective-config-path",
            "effective_config.yaml",
            "--dataset-path",
            "dataset",
            "--output-path",
            "latents.npz",
            "--config-id",
            "M_d",
            "--num-rollout-steps",
            "5",
            "--max-trajectories",
            "3",
            "--custom-metric",
            "metrics.py:custom_loss",
            "--save-every-trajectories",
            "7",
            "--device",
            "cpu",
        ]
    )

    args.handler(args)

    assert calls["checkpoint_path"] == Path("checkpoints/last").resolve()
    assert calls["effective_config_path"] == Path("effective_config.yaml").resolve()
    assert calls["dataset_path"] == Path("dataset").resolve()
    assert calls["output_path"] == Path("latents.npz").resolve()
    assert calls["config_id"] == "M_d"
    assert calls["num_rollout_steps"] == 5
    assert calls["max_trajectories"] == 3
    assert calls["custom_metrics"] == ["metrics.py:custom_loss"]
    assert calls["include_teacher_forced"] is True
    assert calls["save_every_trajectories"] == 7
    assert calls["resume"] is True
    assert calls["device"] == "cpu"


def test_unified_cli_extract_latents_can_exclude_teacher_forced(monkeypatch) -> None:
    calls = {}

    def fake_extract_latents(**kwargs):
        calls.update(kwargs)
        return {"output_path": "latents.npz"}

    monkeypatch.setattr(cli_main, "extract_latents", fake_extract_latents)

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "extract-latents",
            "--checkpoint-path",
            "checkpoints/last",
            "--effective-config-path",
            "effective_config.yaml",
            "--dataset-path",
            "dataset",
            "--output-path",
            "latents.npz",
            "--exclude-teacher-forced",
            "--no-resume",
        ]
    )

    args.handler(args)

    assert calls["include_teacher_forced"] is False
    assert calls["resume"] is False


def test_unified_cli_extract_all_latents_dispatches(monkeypatch) -> None:
    """From Lohith Kanduku's uncommitted walrus-tusk test (2026-10), plus --precision."""
    calls = {}

    def fake_extract_all_latents(**kwargs):
        calls.update(kwargs)
        return {"output_dir": "all_latents", "num_trajectories": 1}

    monkeypatch.setattr(cli_main, "extract_all_latents", fake_extract_all_latents)
    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "extract-all-latents",
            "--checkpoint-path",
            "checkpoints/last",
            "--effective-config-path",
            "effective_config.yaml",
            "--dataset-path",
            "dataset",
            "--output-dir",
            "all_latents",
            "--max-rollout-frames",
            "12",
            "--input-steps",
            "3",
            "--random-seed",
            "41",
            "--only_last",
            "--include-teacher-forced",
            "--precision",
            "fp32",
            "--device",
            "cpu",
        ]
    )

    args.handler(args)

    assert calls["checkpoint_path"] == Path("checkpoints/last").resolve()
    assert calls["effective_config_path"] == Path("effective_config.yaml").resolve()
    assert calls["dataset_path"] == Path("dataset").resolve()
    assert calls["output_dir"] == Path("all_latents").resolve()
    assert calls["max_rollout_frames"] == 12
    assert calls["input_steps"] == 3
    assert calls["random_seed"] == 41
    assert calls["only_last"] is True
    assert calls["include_teacher_forced"] is True
    assert calls["precision"] == "fp32"
    assert calls["device"] == "cpu"


def test_unified_cli_inspect_latents_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_inspect_latents(**kwargs):
        calls.update(kwargs)
        return {
            "path": "embeddings.npz",
            "config_id": "demo",
            "rows": 1,
            "embedding_dim": 2,
            "plottable_columns": ["damage_mae"],
        }

    monkeypatch.setattr(cli_main, "inspect_latents", fake_inspect_latents)

    parser = cli_main.build_parser()
    args = parser.parse_args(["inspect-latents", "embeddings.npz"])

    args.handler(args)

    assert calls["embedding_file"] == Path("embeddings.npz").resolve()


def test_unified_cli_add_latent_column_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_add_latent_column(**kwargs):
        calls.update(kwargs)
        return {"output_path": "augmented.npz"}

    monkeypatch.setattr(cli_main, "run_add_latent_column", fake_run_add_latent_column)

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "add-latent-column",
            "--input",
            "latents.npz",
            "--csv",
            "loss.csv",
            "--output",
            "augmented.npz",
            "--value-column",
            "my_loss",
            "--output-column",
            "custom_loss",
            "--missing",
            "error",
        ]
    )

    args.handler(args)

    assert calls["input_path"] == Path("latents.npz").resolve()
    assert calls["csv_path"] == Path("loss.csv").resolve()
    assert calls["output_path"] == Path("augmented.npz").resolve()
    assert calls["value_column"] == "my_loss"
    assert calls["output_column"] == "custom_loss"
    assert calls["missing"] == "error"


def test_unified_cli_plot_latent_projection_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_plot_latent_projection(**kwargs):
        calls.update(kwargs)
        return {"output_paths": ["plot.png"]}

    monkeypatch.setattr(
        cli_main.plot_latent_projection_cli,
        "run_plot_latent_projection",
        fake_run_plot_latent_projection,
    )

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "plot-latent-projection",
            "first.npz",
            "second.npz",
            "--output-dir",
            "plots",
            "--physical-column",
            "g_c_mean",
            "--format",
            "png",
            "--no-umap",
            "--embedding-kind",
            "autoregressive",
            "--projection-fit-kind",
            "teacher_forced",
            "--crack-init-delta-cutoff",
            "0.05",
            "--max-trajectory-length",
            "100",
            "--descr",
            "run-a",
            "--highlight-trajectory",
            "001",
        ]
    )

    with pytest.warns(FutureWarning, match="deprecated"):
        args.handler(args)

    assert calls["embedding_files"] == [
        Path("first.npz").resolve(),
        Path("second.npz").resolve(),
    ]
    assert calls["output_dir"] == Path("plots").resolve()
    assert calls["physical_columns"] == ["g_c_mean"]
    assert calls["formats"] == ["png"]
    assert calls["include_umap"] is False
    assert calls["embedding_kind"] == "autoregressive"
    assert calls["projection_fit_kind"] == "teacher_forced"
    assert calls["event"] == EventSpec(
        column="delta_d_max",
        threshold=0.05,
        label="crack init",
        slug="crack_init",
    )
    assert calls["max_trajectory_length"] == 100
    assert calls["descr"] == "run-a"
    assert calls["highlight_trajectory"] == "001"


def test_unified_cli_plot_latent_projection_event_spec(monkeypatch, tmp_path: Path) -> None:
    calls = {}

    def fake_run_plot_latent_projection(**kwargs):
        calls.update(kwargs)
        return {"output_paths": []}

    monkeypatch.setattr(
        cli_main.plot_latent_projection_cli,
        "run_plot_latent_projection",
        fake_run_plot_latent_projection,
    )

    spec = tmp_path / "onset.yaml"
    spec.write_text(
        "column: onset_signal\nthreshold: 1.5\nop: '>='\nlabel: onset\nslug: onset\n",
        encoding="utf-8",
    )
    args = cli_main.build_parser().parse_args(
        [
            "plot-latent-projection",
            "first.npz",
            "--output-dir",
            "plots",
            "--physical-column",
            "a_mae",
            "--physical-column",
            "b_max",
            "--event-spec",
            str(spec),
        ]
    )
    args.handler(args)

    assert calls["physical_columns"] == ["a_mae", "b_max"]
    assert calls["event"] == EventSpec(
        column="onset_signal",
        threshold=1.5,
        op=">=",
        label="onset",
        slug="onset",
    )


def test_unified_cli_plot_latent_teacher_drift_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_plot_latent_teacher_drift(**kwargs):
        calls.update(kwargs)
        return {"output_paths": ["plot.png"]}

    monkeypatch.setattr(
        cli_main.plot_latent_teacher_drift_cli,
        "run_plot_latent_teacher_drift",
        fake_run_plot_latent_teacher_drift,
    )

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "plot-latent-teacher-drift",
            "first.npz",
            "second.npz",
            "--output-dir",
            "plots",
            "--crack-init-delta-cutoff",
            "0.03",
            "--normalization",
            "teacher-norm",
            "--spread",
            "minmax",
            "--window-start",
            "10",
            "--window-end",
            "30",
            "--max-trajectory-length",
            "100",
            "--format",
            "png",
            "--no-raw-diagnostic",
            "--time-axis",
            "timesteps",
        ]
    )

    with pytest.warns(FutureWarning, match="deprecated"):
        args.handler(args)

    assert calls["embedding_files"] == [
        Path("first.npz").resolve(),
        Path("second.npz").resolve(),
    ]
    assert calls["output_dir"] == Path("plots").resolve()
    assert calls["event"].column == "delta_d_max"
    assert calls["event"].threshold == 0.03
    assert calls["event"].op == ">"
    assert calls["normalization"] == "teacher-norm"
    assert calls["spread"] == "minmax"
    assert calls["window_start"] == 10.0
    assert calls["window_end"] == 30.0
    assert calls["max_trajectory_length"] == 100
    assert calls["formats"] == ["png"]
    assert calls["include_raw_diagnostic"] is False
    assert calls["time_axis"] == "timesteps"


def test_unified_cli_probe_latent_decodability_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_probe_latent_decodability(**kwargs):
        calls.update(kwargs)
        return {"results": []}

    monkeypatch.setattr(
        cli_main.probe_latent_decodability_cli,
        "run_probe_latent_decodability",
        fake_run_probe_latent_decodability,
    )

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "probe-latent-decodability",
            "embeddings.npz",
            "--output-csv",
            "probe.csv",
            "--continuous-target",
            "damage_max",
            "--initiation-column",
            "damage_max",
            "--initiation-threshold",
            "0.5",
        ]
    )

    args.handler(args)

    assert calls["embedding_files"] == [Path("embeddings.npz").resolve()]
    assert calls["output_csv"] == Path("probe.csv").resolve()
    assert calls["continuous_target"] == "damage_max"
    assert calls["initiation_column"] == "damage_max"
    assert calls["initiation_threshold"] == 0.5


def test_unified_cli_plot_latent_velocity_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_plot_latent_velocity(**kwargs):
        calls.update(kwargs)
        return {"output_path": "velocity.png"}

    monkeypatch.setattr(
        cli_main.plot_latent_velocity_cli,
        "run_plot_latent_velocity",
        fake_run_plot_latent_velocity,
    )

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "plot-latent-velocity",
            "embeddings.npz",
            "--output",
            "velocity.png",
            "--output-dir",
            "velocity_plots",
            "--max-trajectories",
            "2",
            "--initiation-column",
            "damage_max",
            "--initiation-threshold",
            "0.5",
            "--align-to-crack-init",
            "--crack-init-delta-cutoff",
            "0.03",
            "--spread",
            "minmax",
            "--window-start",
            "5",
            "--window-end",
            "15",
            "--max-trajectory-length",
            "100",
            "--format",
            "png",
            "--embedding-kind",
            "all",
        ]
    )

    with pytest.warns(FutureWarning, match="deprecated"):
        args.handler(args)

    assert calls["embedding_files"] == [Path("embeddings.npz").resolve()]
    assert calls["output_path"] == Path("velocity.png").resolve()
    assert calls["output_dir"] == Path("velocity_plots").resolve()
    assert calls["max_trajectories"] == 2
    assert calls["initiation_column"] == "damage_max"
    assert calls["initiation_threshold"] == 0.5
    assert calls["event"].threshold == 0.03
    assert calls["event"].op == ">="
    assert calls["event"].slug == "crack_init"
    assert calls["spread"] == "minmax"
    assert calls["window_start"] == 5.0
    assert calls["window_end"] == 15.0
    assert calls["max_trajectory_length"] == 100
    assert calls["formats"] == ["png"]
    assert calls["embedding_kind"] == "all"


def test_unified_cli_rollout_relaunches_with_torchrun_when_saved_config_is_distributed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints" / "last"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "metadata.pt").write_bytes(b"")
    (checkpoint_dir / "full_checkpoint.pt").write_bytes(b"")
    effective_config = tmp_path / "effective_config.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "distribution": {"distribution_type": "hsdp", "local_size": 4},
            }
        ),
        effective_config,
    )
    manifest_path = tmp_path / "walrus_tusk_manifest.yaml"
    manifest_path.write_text(
        f"effective_config_path: {effective_config}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(
        cli_main,
        "sys",
        type(
            "FakeSys",
            (),
            {
                "argv": [
                    "walrus-tusk",
                    "rollout",
                    "--checkpoint-path",
                    str(checkpoint_dir),
                    "--dataset-path",
                    str(tmp_path / "sample.h5"),
                ],
                "executable": "/usr/bin/python3",
            },
        ),
    )
    exec_calls: list[tuple[str, list[str]]] = []

    def fake_execv(executable: str, argv: list[str]) -> None:
        exec_calls.append((executable, argv))
        raise SystemExit(0)

    monkeypatch.setattr(cli_main.os, "execv", fake_execv)

    args = argparse.Namespace(
        checkpoint_path=str(checkpoint_dir),
        dataset_path=str(tmp_path / "sample.h5"),
        manifest_path=str(manifest_path),
        effective_config_path=None,
        output_dir=None,
        dataset_id=None,
        well_base_path=None,
        max_rollout_steps=None,
        generate_rollout_visuals=False,
        rollout_visualization_format=None,
        visualization_field=None,
    )

    try:
        cli_main._maybe_relaunch_rollout_with_torchrun(args)
    except SystemExit as exc:
        assert exc.code == 0

    assert exec_calls == [
        (
            "/usr/bin/python3",
            [
                "/usr/bin/python3",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                "-m",
                "walrus_tusk.cli.main",
                "rollout",
                "--checkpoint-path",
                str(checkpoint_dir),
                "--dataset-path",
                str(tmp_path / "sample.h5"),
            ],
        )
    ]


def test_unified_cli_render_rollout_video_uses_public_renderer(tmp_path: Path, monkeypatch) -> None:
    calls = {}
    ypred = tmp_path / "ypred_sample.npy"
    yref = tmp_path / "yref_sample.npy"
    ypred.write_bytes(b"")
    yref.write_bytes(b"")

    def fake_render_rollout_video(**kwargs):
        calls.update(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(cli_main, "render_rollout_video", fake_render_rollout_video)
    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "render-rollout-video",
            "--ypred-path",
            str(ypred),
            "--output",
            str(tmp_path / "out.mp4"),
            "--channel-index",
            "3",
        ]
    )

    args.handler(args)

    assert calls["ypred_path"] == ypred.resolve()
    assert calls["yref_path"] == yref.resolve()
    assert calls["channel_index"] == 3


def test_unified_cli_render_rollout_video_resolves_visualization_field(
    tmp_path: Path, monkeypatch
) -> None:
    calls = {}
    ypred = tmp_path / "ypred_sample.npy"
    yref = tmp_path / "yref_sample.npy"
    manifest = tmp_path / "manifest.yaml"
    ypred.write_bytes(b"")
    yref.write_bytes(b"")
    manifest.write_text(
        "variable_field_names: [temperature, damage]\n",
        encoding="utf-8",
    )

    def fake_render_rollout_video(**kwargs):
        calls.update(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(cli_main, "render_rollout_video", fake_render_rollout_video)
    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "render-rollout-video",
            "--ypred-path",
            str(ypred),
            "--output",
            str(tmp_path / "out.mp4"),
            "--manifest-path",
            str(manifest),
            "--visualization-field",
            "damage",
            "--image-output-dir",
            str(tmp_path / "frames"),
        ]
    )

    args.handler(args)

    assert calls["channel_index"] == 1
    assert calls["image_output_dir"] == tmp_path / "frames"


def test_unified_cli_render_rollout_video_discovers_manifest_for_visualization_field(
    tmp_path: Path, monkeypatch
) -> None:
    calls = {}
    dump_dir = tmp_path / "viz" / "valid" / "full_trajectory_dumps"
    dump_dir.mkdir(parents=True)
    ypred = dump_dir / "ypred_sample.npy"
    yref = dump_dir / "yref_sample.npy"
    ypred.write_bytes(b"")
    yref.write_bytes(b"")
    (tmp_path / "walrus_tusk_manifest.yaml").write_text(
        "variable_field_names: [temperature, damage]\n",
        encoding="utf-8",
    )

    def fake_render_rollout_video(**kwargs):
        calls.update(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(cli_main, "render_rollout_video", fake_render_rollout_video)
    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "render-rollout-video",
            "--ypred-path",
            str(ypred),
            "--output",
            str(tmp_path / "out.mp4"),
            "--visualization-field",
            "damage",
        ]
    )

    args.handler(args)

    assert calls["channel_index"] == 1

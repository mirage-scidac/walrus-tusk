from __future__ import annotations

from pathlib import Path

from walrus_tusk.cli import main as cli_main


def test_unified_cli_rollout_subcommand_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_rollout(**kwargs):
        calls.update(kwargs)
        return {"output_dir": "out"}

    monkeypatch.setattr(cli_main, "run_rollout_from_checkpoint", fake_run_rollout)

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

from __future__ import annotations

from pathlib import Path

from walrus_tusk.cli import main as cli_main


def test_unified_cli_rollout_subcommand_dispatches(monkeypatch) -> None:
    calls = {}

    def fake_run_rollout(**kwargs):
        calls.update(kwargs)
        return {"output_dir": "out"}

    monkeypatch.setattr(cli_main, "run_rollout", fake_run_rollout)

    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "rollout",
            "--config",
            "experiment.yaml",
            "--checkpoint-path",
            "checkpoints/last",
            "--generate-rollout-visuals",
            "--rollout-visualization-format",
            "mp4",
            "--visualization-field",
            "damage",
        ]
    )

    args.handler(args)

    assert calls["config_path"] == Path("experiment.yaml")
    assert calls["checkpoint_path_override"] == "checkpoints/last"
    assert calls["generate_visuals_override"] is True
    assert calls["rollout_visualization_format_override"] == "mp4"
    assert calls["visualization_field_override"] == "damage"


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

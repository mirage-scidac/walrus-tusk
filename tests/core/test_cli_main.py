from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from walrus_tusk.cli import main as cli_main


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

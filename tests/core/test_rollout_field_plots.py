from __future__ import annotations

from pathlib import Path

import numpy as np

from walrus_tusk.cli.plot_rollout_fields import build_parser, run_plot_rollout_fields
from walrus_tusk.core.rollout_field_plots import render_rollout_field_comparison_pdf


def _write_dump_pair(root: Path, *, split: str, epoch: int, rank: int, shard: int, data: np.ndarray) -> tuple[Path, Path]:
    ypred_path = root / f"ypred_demo_{split}_epoch{epoch}_rank{rank}_{shard}.npy"
    yref_path = root / f"yref_demo_{split}_epoch{epoch}_rank{rank}_{shard}.npy"
    np.save(ypred_path, data)
    np.save(yref_path, data * 0.5)
    return ypred_path, yref_path


def test_render_rollout_field_comparison_pdf_uses_latest_epoch_and_channel_index(tmp_path: Path) -> None:
    data_old = np.zeros((1, 2, 4, 4, 1, 3), dtype=np.float32)
    data_old[..., 0] = 1.0
    data_old[..., 1] = 2.0
    data_old[..., 2] = 3.0
    data_new = np.ones((2, 2, 4, 4, 1, 3), dtype=np.float32)
    data_new[..., 0] = 4.0
    data_new[..., 1] = 5.0
    data_new[..., 2] = 6.0

    _write_dump_pair(tmp_path, split="test", epoch=4, rank=0, shard=0, data=data_old)
    _write_dump_pair(tmp_path, split="test", epoch=9, rank=0, shard=0, data=data_new)

    output_path = render_rollout_field_comparison_pdf(
        dump_dir=tmp_path,
        split="test",
        epoch=None,
        max_samples=2,
        channel_index=1,
    )

    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"%PDF")
    assert "latest_epoch9" in output_path.name
    assert "channel1" in output_path.name


def test_cli_parser_and_runner_accept_channel_index(tmp_path: Path) -> None:
    data = np.arange(1 * 1 * 3 * 3 * 1 * 2, dtype=np.float32).reshape(1, 1, 3, 3, 1, 2)
    _write_dump_pair(tmp_path, split="valid", epoch=3, rank=0, shard=0, data=data)

    parser = build_parser()
    parsed = parser.parse_args([
        "--dump-dir",
        str(tmp_path),
        "--split",
        "valid",
        "--epoch",
        "3",
        "--max-samples",
        "1",
        "--channel-index",
        "1",
    ])

    assert parsed.channel_index == 1

    result = run_plot_rollout_fields(
        dump_dir=tmp_path,
        split="valid",
        epoch=3,
        max_samples=1,
        channel_index=1,
    )

    assert Path(result["output_pdf"]).exists()
    assert result["channel_index"] == 1
    assert result["split"] == "valid"
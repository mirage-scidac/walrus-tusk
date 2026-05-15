from __future__ import annotations

from pathlib import Path
import os

import numpy as np

from walrus_tusk.phase_field.cli.render_phase_field_video import (
    _latest_prediction_dump,
    _matching_reference_dump,
    _trajectory_frames,
)


def test_matching_reference_dump_uses_walrus_dump_names(tmp_path: Path) -> None:
    ypred = tmp_path / "ypred_dataset_valid_epoch20_rank0_0.npy"
    yref = tmp_path / "yref_dataset_valid_epoch20_rank0_0.npy"
    ypred.write_bytes(b"")
    yref.write_bytes(b"")

    assert _matching_reference_dump(ypred) == yref


def test_latest_prediction_dump_picks_newest_file(tmp_path: Path) -> None:
    older = tmp_path / "ypred_dataset_valid_epoch10_rank0_0.npy"
    newer = tmp_path / "ypred_dataset_valid_epoch20_rank0_0.npy"
    older.write_bytes(b"old")
    newer.write_bytes(b"new")
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))

    assert _latest_prediction_dump(tmp_path) == newer


def test_trajectory_frames_selects_sample_channel_and_stride() -> None:
    trajectory = np.arange(2 * 5 * 3 * 4 * 2, dtype=np.float32).reshape(2, 5, 3, 4, 2)

    frames = _trajectory_frames(
        trajectory,
        sample_index=1,
        channel_index=1,
        start=1,
        stop=5,
        stride=2,
    )

    assert len(frames) == 2
    np.testing.assert_array_equal(frames[0], trajectory[1, 1, :, :, 1])
    np.testing.assert_array_equal(frames[1], trajectory[1, 3, :, :, 1])

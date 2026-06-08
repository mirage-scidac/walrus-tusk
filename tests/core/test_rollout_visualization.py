from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from walrus_tusk.core.dump_discovery import _latest_prediction_dump, _matching_reference_dump
from walrus_tusk.core import rollout_visualization as viz_mod
from walrus_tusk.core.rollout_visualization import _trajectory_frames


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


def test_resolve_dump_field_names_prefers_manifest() -> None:
    manifest = {
        "variable_field_names": ["huss", "rhus", "sic", "sit"],
        "effective_config_path": "/missing/effective_config.yaml",
    }

    assert viz_mod.resolve_dump_field_names(manifest) == ["huss", "rhus", "sic", "sit"]


def test_resolve_dump_field_names_falls_back_to_effective_config(tmp_path: Path) -> None:
    effective_config = tmp_path / "effective.yaml"
    effective_config.write_text(
        "walrus_tusk:\n  variable_field_names: [temperature, damage]\n",
        encoding="utf-8",
    )

    assert viz_mod.resolve_dump_field_names(
        {
            "manifest_path": str(tmp_path / "walrus_tusk_manifest.yaml"),
            "effective_config_path": str(effective_config),
        }
    ) == [
        "temperature",
        "damage",
    ]


def test_render_video_sanitizes_all_nan_predictions(tmp_path: Path, monkeypatch) -> None:
    pred = np.full((1, 2, 4, 4, 1, 1), np.nan, dtype=np.float32)
    ref = np.ones((1, 2, 4, 4, 1, 1), dtype=np.float32)
    ypred_path = tmp_path / "ypred.npy"
    yref_path = tmp_path / "yref.npy"
    out_path = tmp_path / "out.mp4"
    np.save(ypred_path, pred)
    np.save(yref_path, ref)

    def fake_render_comparison_png(**kwargs):
        assert np.isfinite(kwargs["pred"]).all()
        assert np.isfinite(kwargs["ref"]).all()
        return b"fake-png"

    monkeypatch.setattr(viz_mod, "_render_comparison_png", fake_render_comparison_png)
    monkeypatch.setattr(viz_mod, "_rendered_images_from_png_bytes", lambda blobs: [np.zeros((2, 2, 3), dtype=np.uint8)])
    monkeypatch.setattr(viz_mod, "_write_video", lambda output_path, rendered_images, fps, speed: output_path.write_bytes(b"ok"))

    rendered = viz_mod.render_video(
        ypred_path=ypred_path,
        yref_path=yref_path,
        output_path=out_path,
    )

    assert rendered == out_path
    assert out_path.exists()


def test_render_video_truncates_to_shared_prediction_reference_horizon(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pred = np.ones((1, 13, 4, 4, 1), dtype=np.float32)
    ref = np.zeros((1, 20, 4, 4, 1), dtype=np.float32)
    ypred_path = tmp_path / "ypred.npy"
    yref_path = tmp_path / "yref.npy"
    out_path = tmp_path / "out.mp4"
    np.save(ypred_path, pred)
    np.save(yref_path, ref)
    rendered_steps = []

    def fake_render_comparison_png(**kwargs):
        rendered_steps.append(kwargs["step"])
        return b"fake-png"

    monkeypatch.setattr(viz_mod, "_render_comparison_png", fake_render_comparison_png)
    monkeypatch.setattr(
        viz_mod,
        "_rendered_images_from_png_bytes",
        lambda blobs: [np.zeros((2, 2, 3), dtype=np.uint8) for _ in blobs],
    )
    monkeypatch.setattr(
        viz_mod,
        "_write_video",
        lambda output_path, rendered_images, fps, speed: output_path.write_bytes(b"ok"),
    )

    rendered = viz_mod.render_video(
        ypred_path=ypred_path,
        yref_path=yref_path,
        output_path=out_path,
    )

    assert rendered == out_path
    assert out_path.exists()
    assert rendered_steps == list(range(13))


def test_render_video_writes_individual_panel_images(tmp_path: Path, monkeypatch) -> None:
    pred = np.ones((1, 2, 4, 4, 1), dtype=np.float32)
    ref = np.zeros((1, 2, 4, 4, 1), dtype=np.float32)
    ypred_path = tmp_path / "ypred.npy"
    yref_path = tmp_path / "yref.npy"
    out_path = tmp_path / "out.mp4"
    frame_dir = tmp_path / "frames"
    np.save(ypred_path, pred)
    np.save(yref_path, ref)

    monkeypatch.setattr(viz_mod, "_render_comparison_png", lambda **kwargs: b"fake-png")
    monkeypatch.setattr(
        viz_mod,
        "_rendered_images_from_png_bytes",
        lambda blobs: [np.zeros((2, 2, 3), dtype=np.uint8) for _ in blobs],
    )
    monkeypatch.setattr(
        viz_mod,
        "_write_video",
        lambda output_path, rendered_images, fps, speed: output_path.write_bytes(b"ok"),
    )
    monkeypatch.setattr(
        viz_mod,
        "_render_panel_png",
        lambda **kwargs: kwargs["title"].encode("utf-8"),
    )

    rendered = viz_mod.render_video(
        ypred_path=ypred_path,
        yref_path=yref_path,
        output_path=out_path,
        image_output_dir=frame_dir,
    )

    assert rendered == out_path
    assert out_path.exists()
    expected_names = {
        "step_000000_ground_truth.png",
        "step_000000_predicted.png",
        "step_000000_error.png",
        "step_000001_ground_truth.png",
        "step_000001_predicted.png",
        "step_000001_error.png",
    }
    assert {path.name for path in frame_dir.iterdir()} == expected_names
    assert (frame_dir / "step_000001_error.png").read_bytes() == b"error step 1"

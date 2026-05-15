from __future__ import annotations

from pathlib import Path

import yaml

from walrus_tusk.phase_field.cli import prepare_data as prepare_mod


def _write_prepare_config(
    root: Path,
    *,
    enforce_damage_only: bool = True,
    time_crop: dict | None = None,
    spatial_resize: dict | None = None,
) -> Path:
    cfg = {
        "dataset": {
            "dataset_id": "phase_field_steel_horizontal_v1",
            "local_snapshot_dir": str(root / "snapshot"),
            "local_cache_dir": str(root / "cache"),
            "auto_download_if_missing": True,
            "auto_download_archive": "test_z_batch_000.tar.gz",
            "enforce_damage_only": enforce_damage_only,
            "constant_channel_values": {
                "density": 0.5,
                "g_c": 0.6,
            },
            "time_crop": time_crop or {"start_index": 0},
            "spatial_resize": spatial_resize,
            "split": {"train_fraction": 0.9, "val_fraction": 0.1},
            "fake_3d": {"enabled": False, "depth": 1, "mode": "repeat_plane"},
        }
    }
    cfg_path = root / "prepare.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_prepare_auto_download_when_sources_missing(tmp_path: Path, monkeypatch) -> None:
    cfg_path = _write_prepare_config(tmp_path)
    calls = {"downloaded": False}

    def _fake_download_demo_archive(**kwargs):
        calls["downloaded"] = True
        snapshot_root = Path(kwargs["snapshot_root"])
        target = snapshot_root / kwargs["relative_path"]
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "test_z_batch_000.tar.gz"
        archive.write_bytes(b"dummy")
        return archive

    def _fake_convert_hf_phase_field_subset(**kwargs):
        assert kwargs["time_crop_cfg"].start_index == 0
        assert kwargs["time_crop_cfg"].start_time is None
        return {
            "dataset_id": "phase_field_steel_horizontal_v1",
            "output_root": str(tmp_path / "cache" / "phase_field_steel_horizontal_v1"),
            "samples_total": 1,
            "samples_train": 1,
            "samples_valid": 0,
            "derived_variable_channels": [],
            "variable_field_names": ["damage"],
            "constant_field_names": ["density", "g_c"],
        }

    monkeypatch.setattr(prepare_mod, "_download_demo_archive", _fake_download_demo_archive)
    monkeypatch.setattr(
        prepare_mod,
        "convert_hf_phase_field_subset",
        _fake_convert_hf_phase_field_subset,
    )

    summary = prepare_mod.run_prepare(cfg_path, max_samples=1, auto_download_if_missing=False)
    assert calls["downloaded"] is True
    assert summary["variable_field_names"] == ["damage"]
    assert summary["constant_field_names"] == ["density", "g_c"]


def test_prepare_passes_time_crop_config(tmp_path: Path, monkeypatch) -> None:
    cfg_path = _write_prepare_config(
        tmp_path,
        time_crop={"start_index": 12, "start_time": 0.25},
    )

    def _fake_download_demo_archive(**kwargs):
        snapshot_root = Path(kwargs["snapshot_root"])
        target = snapshot_root / kwargs["relative_path"]
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "test_z_batch_000.tar.gz"
        archive.write_bytes(b"dummy")
        return archive

    def _fake_convert_hf_phase_field_subset(**kwargs):
        assert kwargs["time_crop_cfg"].start_index == 12
        assert kwargs["time_crop_cfg"].start_time == 0.25
        return {
            "dataset_id": "phase_field_steel_horizontal_v1",
            "output_root": str(tmp_path / "cache" / "phase_field_steel_horizontal_v1"),
            "samples_total": 1,
            "samples_train": 1,
            "samples_valid": 0,
            "derived_variable_channels": [],
            "variable_field_names": ["damage"],
            "constant_field_names": ["density", "g_c"],
        }

    monkeypatch.setattr(prepare_mod, "_download_demo_archive", _fake_download_demo_archive)
    monkeypatch.setattr(
        prepare_mod,
        "convert_hf_phase_field_subset",
        _fake_convert_hf_phase_field_subset,
    )

    prepare_mod.run_prepare(cfg_path, max_samples=1, auto_download_if_missing=False)


def test_prepare_passes_spatial_resize_config(tmp_path: Path, monkeypatch) -> None:
    cfg_path = _write_prepare_config(
        tmp_path,
        spatial_resize={"target_shape": [64, 64], "mode": "bilinear", "align_corners": False},
    )

    def _fake_download_demo_archive(**kwargs):
        snapshot_root = Path(kwargs["snapshot_root"])
        target = snapshot_root / kwargs["relative_path"]
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "test_z_batch_000.tar.gz"
        archive.write_bytes(b"dummy")
        return archive

    def _fake_convert_hf_phase_field_subset(**kwargs):
        resize_cfg = kwargs["spatial_resize_cfg"]
        assert resize_cfg is not None
        assert resize_cfg.target_shape == (64, 64)
        assert resize_cfg.mode == "bilinear"
        assert resize_cfg.align_corners is False
        return {
            "dataset_id": "phase_field_steel_horizontal_v1",
            "output_root": str(tmp_path / "cache" / "phase_field_steel_horizontal_v1"),
            "samples_total": 1,
            "samples_train": 1,
            "samples_valid": 0,
            "derived_variable_channels": [],
            "variable_field_names": ["damage"],
            "constant_field_names": ["density", "g_c"],
        }

    monkeypatch.setattr(prepare_mod, "_download_demo_archive", _fake_download_demo_archive)
    monkeypatch.setattr(
        prepare_mod,
        "convert_hf_phase_field_subset",
        _fake_convert_hf_phase_field_subset,
    )

    prepare_mod.run_prepare(cfg_path, max_samples=1, auto_download_if_missing=False)


def test_prepare_damage_only_contract_raises_on_extra_variable_channel(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg_path = _write_prepare_config(tmp_path, enforce_damage_only=True)

    def _fake_download_demo_archive(**kwargs):
        snapshot_root = Path(kwargs["snapshot_root"])
        target = snapshot_root / kwargs["relative_path"]
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "test_z_batch_000.tar.gz"
        archive.write_bytes(b"dummy")
        return archive

    def _fake_convert_hf_phase_field_subset(**kwargs):
        return {
            "dataset_id": "phase_field_steel_horizontal_v1",
            "output_root": str(tmp_path / "cache" / "phase_field_steel_horizontal_v1"),
            "samples_total": 1,
            "samples_train": 1,
            "samples_valid": 0,
            "derived_variable_channels": ["history"],
            "variable_field_names": ["damage", "history"],
            "constant_field_names": ["density", "g_c"],
        }

    monkeypatch.setattr(prepare_mod, "_download_demo_archive", _fake_download_demo_archive)
    monkeypatch.setattr(
        prepare_mod,
        "convert_hf_phase_field_subset",
        _fake_convert_hf_phase_field_subset,
    )

    try:
        prepare_mod.run_prepare(cfg_path, max_samples=1, auto_download_if_missing=False)
    except ValueError as exc:
        assert "Damage-only demo contract violated" in str(exc)
    else:
        raise AssertionError("Expected ValueError for damage-only contract violation")

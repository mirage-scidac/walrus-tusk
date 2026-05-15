from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.phase_field.conversion import (
    Fake3DConfig,
    SplitConfig,
    SpatialResizeConfig,
    TimeCropConfig,
    convert_hf_phase_field_subset,
)
from walrus_tusk.core.config import load_experiment_config
from walrus_tusk.phase_field.registry import (
    get_dataset_spec,
    resolve_snapshot_dataset_dir,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Prepare phase-field dataset cache")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--auto-download-if-missing",
        action="store_true",
        help=(
            "If snapshot data is missing, download the demo archive from Hugging Face "
            "before conversion."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional maximum number of samples to convert for quick smoke runs.",
    )
    return parser


def _load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required. Install with `pip install pyyaml`.") from exc

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config {path}")
    return data


def _has_local_sources(dataset_dir: Path) -> bool:
    if not dataset_dir.exists():
        return False
    for suffix in ("*.h5", "*.hdf5", "*.tar.gz"):
        if any(dataset_dir.rglob(suffix)):
            return True
    return False


def _download_demo_archive(
    *,
    repo_id: str,
    relative_path: str,
    snapshot_root: Path,
    archive_filename: str,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "huggingface_hub is required for auto-download. Install it first."
        ) from exc

    archive_path = (
        archive_filename
        if "/" in archive_filename
        else f"{relative_path}/{archive_filename}"
    )
    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=archive_path,
        local_dir=str(snapshot_root),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


def _validate_damage_only_contract(summary: dict[str, Any]) -> None:
    variable_field_names = summary.get("variable_field_names", [])
    derived_variable_channels = summary.get("derived_variable_channels", [])
    if variable_field_names != ["damage"] or derived_variable_channels != []:
        raise ValueError(
            "Damage-only demo contract violated: expected variable_field_names=['damage'] "
            "and derived_variable_channels=[]"
        )


def _resolve_constant_channel_values(dataset_cfg: dict) -> dict[str, float]:
    values_cfg = dataset_cfg.get("constant_channel_values", {})
    if values_cfg is None:
        values_cfg = {}
    if not isinstance(values_cfg, dict):
        raise ValueError("dataset.constant_channel_values must be a mapping")

    resolved: dict[str, float] = {}
    for name, value in values_cfg.items():
        if not isinstance(name, str) or not name:
            raise ValueError("dataset.constant_channel_values keys must be non-empty strings")
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Constant channel '{name}' must be a numeric scalar; "
                f"got {type(value).__name__}"
            )
        resolved[name] = float(value)

    return resolved


def _resolve_time_crop_config(dataset_cfg: dict) -> TimeCropConfig:
    raw = dataset_cfg.get("time_crop", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("dataset.time_crop must be a mapping")

    start_index = raw.get("start_index", raw.get("delay_steps", 0))
    start_time = raw.get("start_time", None)
    if start_index is None:
        start_index = 0
    if not isinstance(start_index, int):
        raise ValueError("dataset.time_crop.start_index must be an integer")
    if start_time is not None and not isinstance(start_time, (int, float)):
        raise ValueError("dataset.time_crop.start_time must be numeric when set")

    return TimeCropConfig(
        start_index=int(start_index),
        start_time=None if start_time is None else float(start_time),
    )


def _resolve_spatial_resize_config(dataset_cfg: dict) -> SpatialResizeConfig | None:
    raw = dataset_cfg.get("spatial_resize", {})
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("dataset.spatial_resize must be a mapping")

    target_shape = raw.get("target_shape")
    if target_shape is None:
        return None
    if not isinstance(target_shape, (list, tuple)) or len(target_shape) != 2:
        raise ValueError("dataset.spatial_resize.target_shape must be a 2-item sequence")

    parsed_target_shape: tuple[int, int] = tuple(int(dim) for dim in target_shape)
    if any(dim <= 0 for dim in parsed_target_shape):
        raise ValueError("dataset.spatial_resize.target_shape values must be positive")

    mode = str(raw.get("mode", "bilinear"))
    if mode != "bilinear":
        raise ValueError("dataset.spatial_resize.mode currently supports only 'bilinear'")

    return SpatialResizeConfig(
        target_shape=parsed_target_shape,
        mode=mode,
        align_corners=bool(raw.get("align_corners", False)),
    )


def _format_bytes(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)
    unit = units[0]
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            break
        size /= 1024.0
    return f"{size:.1f} {unit}"


def run_prepare(
    config_path: Path,
    max_samples: int | None,
    auto_download_if_missing: bool = False,
) -> dict:
    raw_cfg = _load_yaml(config_path)
    cfg = (
        load_experiment_config(config_path).experiment_cfg
        if "base_config" in raw_cfg
        else raw_cfg
    )
    dataset_cfg = cfg.get("dataset", {})
    if not isinstance(dataset_cfg, dict):
        raise ValueError("Config field 'dataset' must be a mapping")

    dataset_id = dataset_cfg.get("dataset_id")
    if not isinstance(dataset_id, str):
        raise ValueError("Config field 'dataset.dataset_id' must be a string")

    snapshot_root = dataset_cfg.get("local_snapshot_dir")
    cache_root = dataset_cfg.get("local_cache_dir")
    if not isinstance(snapshot_root, str) or not isinstance(cache_root, str):
        raise ValueError(
            "Config fields 'dataset.local_snapshot_dir' and 'dataset.local_cache_dir' must be strings"
        )

    split_raw = dataset_cfg.get("split", {})
    split_cfg = SplitConfig(
        train_fraction=float(split_raw.get("train_fraction", 0.9)),
        val_fraction=float(split_raw.get("val_fraction", 0.1)),
    )
    fake3d_raw = dataset_cfg.get("fake_3d", {})
    fake_3d_cfg = Fake3DConfig(
        enabled=bool(fake3d_raw.get("enabled", False)),
        depth=int(fake3d_raw.get("depth", 1)),
        mode=str(fake3d_raw.get("mode", "repeat_plane")),
    )
    derived_channels_raw = dataset_cfg.get("derived_variable_channels", [])
    if not isinstance(derived_channels_raw, list) or not all(
        isinstance(x, str) for x in derived_channels_raw
    ):
        raise ValueError(
            "Config field 'dataset.derived_variable_channels' must be a list of strings"
        )

    variable_field_names = ["damage"] + list(derived_channels_raw)
    resolved_constant_channel_values = _resolve_constant_channel_values(dataset_cfg)
    constant_field_names = list(resolved_constant_channel_values)
    time_crop_cfg = _resolve_time_crop_config(dataset_cfg)
    spatial_resize_cfg = _resolve_spatial_resize_config(dataset_cfg)

    auto_download = bool(dataset_cfg.get("auto_download_if_missing", False))
    if auto_download_if_missing:
        auto_download = True

    enforce_damage_only = bool(dataset_cfg.get("enforce_damage_only", False))
    auto_download_archive = str(
        dataset_cfg.get("auto_download_archive", "test_z_batch_000.tar.gz")
    )

    spec = get_dataset_spec(dataset_id)
    snapshot_root_path = Path(snapshot_root).expanduser().resolve()
    dataset_dir = resolve_snapshot_dataset_dir(snapshot_root_path, spec)
    if not _has_local_sources(dataset_dir):
        if not auto_download:
            raise FileNotFoundError(
                f"No local dataset sources found under {dataset_dir}. "
                "Set dataset.auto_download_if_missing=true or pass --auto-download-if-missing."
            )
        _download_demo_archive(
            repo_id=spec.hf_repo_id,
            relative_path=spec.relative_path,
            snapshot_root=snapshot_root_path,
            archive_filename=auto_download_archive,
        )

    summary = convert_hf_phase_field_subset(
        dataset_spec=spec,
        dataset_dir=dataset_dir,
        converted_root=cache_root,
        fake_3d_cfg=fake_3d_cfg,
        split_cfg=split_cfg,
        derived_variable_channels=list(derived_channels_raw),
        variable_field_names=variable_field_names,
        constant_field_names=constant_field_names,
        constant_channel_values=resolved_constant_channel_values,
        time_crop_cfg=time_crop_cfg,
        spatial_resize_cfg=spatial_resize_cfg,
        max_samples=max_samples,
    )
    if enforce_damage_only:
        _validate_damage_only_contract(summary)
    return summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary = run_prepare(
        Path(args.config),
        args.max_samples,
        auto_download_if_missing=args.auto_download_if_missing,
    )
    print("Conversion complete")
    print(f"Dataset: {summary['dataset_id']}")
    print(f"Output : {summary['output_root']}")
    print(
        f"Samples: {summary['samples_total']} "
        f"(train={summary['samples_train']}, valid={summary['samples_valid']})"
    )
    print(f"Sources: {summary['sources_scanned']}")

    time_crop = summary.get("time_crop", {})
    if isinstance(time_crop, dict):
        samples = time_crop.get("samples", [])
        print(
            "Time crop: "
            f"start_index={time_crop.get('requested_start_index', 0)} "
            f"start_time={time_crop.get('requested_start_time', None)}"
        )
        if isinstance(samples, list) and samples:
            applied_indices = [
                int(s.get("applied_start_index", 0))
                for s in samples
                if isinstance(s, dict)
            ]
            frames_removed = [
                int(s.get("frames_removed", 0))
                for s in samples
                if isinstance(s, dict)
            ]
            if applied_indices:
                print(
                    "Applied crop: "
                    f"start_index min={min(applied_indices)} max={max(applied_indices)}; "
                    f"frames_removed min={min(frames_removed)} max={max(frames_removed)}"
                )

    sample_stats = summary.get("sample_statistics", {})
    if isinstance(sample_stats, dict):
        time_steps = sample_stats.get("time_steps", {})
        time_duration = sample_stats.get("time_duration", {})
        spatial_shapes = sample_stats.get("spatial_shapes", [])
        if isinstance(time_steps, dict):
            print(
                "Time steps per sample: "
                f"min={time_steps.get('min', 0)} "
                f"max={time_steps.get('max', 0)} "
                f"mean={time_steps.get('mean', 0.0):.2f}"
            )
        if isinstance(time_duration, dict):
            print(
                "Time span per sample: "
                f"min={time_duration.get('min', 0.0):.6g} "
                f"max={time_duration.get('max', 0.0):.6g} "
                f"mean={time_duration.get('mean', 0.0):.6g}"
            )
        if isinstance(spatial_shapes, list) and spatial_shapes:
            print("Spatial shapes:")
            for entry in spatial_shapes:
                if not isinstance(entry, dict):
                    continue
                shape = entry.get("shape", [])
                count = entry.get("count", 0)
                print(f"  - {tuple(shape)} x {count}")

    source_details = summary.get("source_details", [])
    if isinstance(source_details, list) and source_details:
        print("Source files:")
        for entry in source_details:
            if not isinstance(entry, dict):
                continue
            path = str(entry.get("path", ""))
            source_type = str(entry.get("type", "unknown"))
            size_bytes = int(entry.get("size_bytes", 0))
            samples_converted = int(entry.get("samples_converted", 0))
            print(
                f"  - {Path(path).name}: type={source_type} "
                f"size={_format_bytes(size_bytes)} samples={samples_converted}"
            )


if __name__ == "__main__":
    main()

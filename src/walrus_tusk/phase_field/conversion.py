from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import tarfile
from typing import Any

import numpy as np

from .registry import DatasetSpec


@dataclass(frozen=True)
class Fake3DConfig:
    enabled: bool = False
    depth: int = 1
    mode: str = "repeat_plane"


def repeat_plane_to_3d(field_2d: np.ndarray, depth: int) -> np.ndarray:
    """Create deterministic fake-3D data by repeating a 2D plane.

    Expects input shape (..., H, W). Returns (..., H, W, D).
    """

    if depth < 1:
        raise ValueError("depth must be >= 1")
    expanded = np.expand_dims(field_2d, axis=-1)
    return np.repeat(expanded, repeats=depth, axis=-1)


def maybe_fake_3d(field: np.ndarray, cfg: Fake3DConfig) -> np.ndarray:
    if not cfg.enabled:
        return field
    if cfg.mode != "repeat_plane":
        raise ValueError(f"Unsupported fake_3d mode: {cfg.mode}")
    return repeat_plane_to_3d(field, cfg.depth)


def build_history_from_damage(damage: np.ndarray) -> np.ndarray:
    """Future hook for history-enabled datasets.

    The current demo does not write history by default. When a future dataset or
    model needs it, history can be derived from damage here or supplied natively.
    """

    return np.maximum.accumulate(damage, axis=0)


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.9
    val_fraction: float = 0.1


@dataclass(frozen=True)
class TimeCropConfig:
    start_index: int = 0
    start_time: float | None = None


@dataclass(frozen=True)
class SpatialResizeConfig:
    target_shape: tuple[int, int]
    mode: str = "bilinear"
    align_corners: bool = False


def resize_spatial_field(field: np.ndarray, cfg: SpatialResizeConfig) -> np.ndarray:
    """Resize a time-major 2D field array to a smaller or larger spatial grid."""

    if field.ndim != 3:
        raise ValueError(f"Expected [T, H, W] field data, got shape {field.shape}")
    if len(cfg.target_shape) != 2:
        raise ValueError("SpatialResizeConfig.target_shape must have exactly 2 values")

    import torch
    import torch.nn.functional as F

    tensor = torch.from_numpy(np.asarray(field, dtype=np.float32)).unsqueeze(1)
    resized = F.interpolate(
        tensor,
        size=tuple(int(dim) for dim in cfg.target_shape),
        mode=cfg.mode,
        align_corners=cfg.align_corners,
    )
    return resized.squeeze(1).cpu().numpy()


def crop_time_series(
    damage: np.ndarray,
    time_values: np.ndarray,
    cfg: TimeCropConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Drop early trajectory frames before writing the converted cache."""

    if cfg.start_index < 0:
        raise ValueError("dataset.time_crop.start_index must be >= 0")
    if cfg.start_time is not None and not np.isfinite(cfg.start_time):
        raise ValueError("dataset.time_crop.start_time must be finite when set")
    if damage.shape[0] != len(time_values):
        raise ValueError(
            "Damage and time arrays must have matching leading dimensions; "
            f"got {damage.shape[0]} and {len(time_values)}"
        )

    time_start_index = 0
    if cfg.start_time is not None:
        time_start_index = int(np.searchsorted(time_values, cfg.start_time, side="left"))
    start_index = max(int(cfg.start_index), time_start_index)
    if start_index >= len(time_values):
        raise ValueError(
            "Time crop removed all frames: "
            f"start_index={cfg.start_index}, start_time={cfg.start_time}, "
            f"trajectory_length={len(time_values)}"
        )

    cropped_damage = damage[start_index:]
    cropped_time_values = time_values[start_index:]
    metadata = {
        "requested_start_index": int(cfg.start_index),
        "requested_start_time": None if cfg.start_time is None else float(cfg.start_time),
        "applied_start_index": int(start_index),
        "applied_start_time": float(time_values[start_index]),
        "original_n_steps": int(len(time_values)),
        "cropped_n_steps": int(len(cropped_time_values)),
        "frames_removed": int(start_index),
    }
    return cropped_damage, cropped_time_values, metadata


def _normalize_derived_variable_channels(
    derived_variable_channels: list[str] | None,
) -> list[str]:
    if derived_variable_channels is None:
        return []
    out: list[str] = []
    for name in derived_variable_channels:
        if not isinstance(name, str):
            raise ValueError("All derived_variable_channels entries must be strings")
        norm = name.strip()
        if not norm:
            raise ValueError("derived_variable_channels entries must be non-empty strings")
        if norm == "damage":
            raise ValueError("'damage' is a base variable channel and should not be listed as derived")
        if norm not in out:
            out.append(norm)
    return out


def _build_derived_variable_fields(
    damage: np.ndarray,
    derived_variable_channels: list[str],
) -> dict[str, np.ndarray]:
    calculators = {
        "history": build_history_from_damage,
    }
    out: dict[str, np.ndarray] = {}
    for name in derived_variable_channels:
        fn = calculators.get(name)
        if fn is None:
            raise ValueError(
                f"Unsupported derived variable channel '{name}'. "
                "Add a converter implementation in conversion._build_derived_variable_fields."
            )
        out[name] = fn(damage)
    return out


TIME_KEY_PATTERN = re.compile(r"fracture at time\s*=\s*(.+)$", re.IGNORECASE)


def parse_time_from_key(key: str) -> float | None:
    """Extract numeric time from keys like '... fracture at time = 001_2.0e-09'."""

    match = TIME_KEY_PATTERN.search(key)
    if not match:
        return None
    raw = match.group(1).strip()
    time_token = raw.split("_")[-1]
    try:
        return float(time_token)
    except ValueError:
        return None


def split_for_uid(uid: str, split: SplitConfig) -> str:
    """Deterministic per-sample split using a hash of sample uid."""

    if split.train_fraction <= 0 or split.train_fraction >= 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if split.val_fraction <= 0 or split.val_fraction >= 1:
        raise ValueError("val_fraction must be in (0, 1)")
    total = split.train_fraction + split.val_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_fraction + val_fraction must equal 1.0")

    digest = hashlib.md5(uid.encode("utf-8")).hexdigest()
    bucket = (int(digest, 16) % 10_000) / 10_000.0
    return "train" if bucket < split.train_fraction else "valid"


def discover_sources(dataset_dir: str | Path) -> list[Path]:
    """Return h5/hdf5 or tar.gz sources from a dataset directory."""

    root = Path(dataset_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    direct = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"}
    )
    archives = sorted(
        p
        for p in root.rglob("*.tar.gz")
        if p.is_file()
    )
    sources = direct + archives
    if not sources:
        raise FileNotFoundError(f"No .h5/.hdf5 or .tar.gz files found under {root}")
    return sources


def _import_h5py():
    try:
        import h5py  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "h5py is required for conversion. Install it in your environment first."
        ) from exc
    return h5py


def _iter_h5_handles(source: Path):
    """Yield (sample_uid, h5_file_handle) from direct h5 files or tar.gz members."""

    h5py = _import_h5py()
    if source.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(source, "r") as h5f:
            yield f"{source.name}::root", h5f
        return

    if source.name.endswith(".tar.gz"):
        with tarfile.open(source, mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.lower().endswith(".h5"):
                    continue
                file_obj = tf.extractfile(member)
                if file_obj is None:
                    continue
                blob = file_obj.read()
                with h5py.File(io.BytesIO(blob), "r") as h5f:
                    yield f"{source.name}::{member.name}", h5f
        return

    raise ValueError(f"Unsupported source type: {source}")


def _extract_damage_series(h5f: Any) -> tuple[np.ndarray, np.ndarray]:
    key_time_pairs: list[tuple[str, float]] = []
    for key in h5f.keys():
        parsed = parse_time_from_key(key)
        if parsed is not None:
            key_time_pairs.append((key, parsed))
    if not key_time_pairs:
        raise ValueError("No fracture time-series keys found in HDF5 file")

    key_time_pairs.sort(key=lambda x: x[1])
    time_values = np.asarray([t for _, t in key_time_pairs], dtype=np.float32)
    frames = [np.asarray(h5f[k], dtype=np.float32) for k, _ in key_time_pairs]
    damage = np.stack(frames, axis=0)
    return damage, time_values


def encode_material_value(material: str) -> float:
    lookup = {
        "steel": 1.0,
        "aluminum": 2.0,
        "pbx": 3.0,
        "shale": 4.0,
        "tungsten": 5.0,
    }
    return lookup.get(material.lower(), 0.0)


def encode_loading_value(loading: str) -> float:
    loading_norm = loading.lower()
    if "horizontal" in loading_norm:
        return 1.0
    if "combined" in loading_norm or "biaxial" in loading_norm or "xz" in loading_norm:
        return 2.0
    if "vertical" in loading_norm or loading_norm.startswith("z"):
        return 3.0
    return 0.0


def _build_constant_channel_like(reference: np.ndarray, value: float) -> np.ndarray:
    return np.full((*reference.shape, 1), fill_value=value, dtype=np.float32)


def _write_sample_hdf5(
    output_path: Path,
    uid: str,
    dataset_spec: DatasetSpec,
    damage: np.ndarray,
    derived_variable_fields: dict[str, np.ndarray],
    variable_field_names: list[str],
    constant_field_names: list[str],
    constant_channel_values: dict[str, float],
    time_values: np.ndarray,
    fake_3d_cfg: Fake3DConfig,
) -> dict[str, Any]:
    h5py = _import_h5py()
    
    n_steps = len(time_values)    # Get time steps from the actual time array
    spatial_shape = damage.shape[1:]  # Keep all 3 spatial dimensions!
    n_spatial_dims = len(spatial_shape)
    
    with h5py.File(output_path, "w") as f:
        # Base attributes
        f.attrs["dataset_name"] = dataset_spec.dataset_id
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = n_spatial_dims
        f.attrs["n_trajectories"] = 1
        
        sim_params = []
        for name in constant_field_names:
            sim_params.append(name)
            f.attrs[name] = float(constant_channel_values[name])
        f.attrs["simulation_parameters"] = sim_params
        
        # Dimensions
        dims = f.create_group("dimensions")
        spatial_dim_names = ["x", "y", "z"][:n_spatial_dims]
        dims.attrs["spatial_dims"] = spatial_dim_names
        
        time_dset = dims.create_dataset("time", data=time_values)
        time_dset.attrs["time_varying"] = True
        time_dset.attrs["sample_varying"] = False
        
        for i, dim_name in enumerate(spatial_dim_names):
            coords = np.linspace(0, 1, spatial_shape[i], endpoint=True)
            dset = dims.create_dataset(dim_name, data=coords)
            dset.attrs["time_varying"] = False
            dset.attrs["sample_varying"] = False
            
        # Boundary Conditions
        boundaries = f.create_group("boundary_conditions")
        for i, dim_name in enumerate(spatial_dim_names):
            open_bc = boundaries.create_group(f"{dim_name}_open")
            mask = np.ones(spatial_shape[i], dtype=np.int8)
            open_bc.create_dataset("mask", data=mask, dtype=np.int8)
            open_bc.attrs["bc_type"] = "OPEN"
            open_bc.attrs["associated_dims"] = [dim_name]
            open_bc.attrs["associated_fields"] = []
            open_bc.attrs["sample_varying"] = False
            open_bc.attrs["time_varying"] = False
            
        # Scalars
        scalars = f.create_group("scalars")
        scalars.attrs["field_names"] = sim_params
        for name in constant_field_names:
            val = float(constant_channel_values[name])
            scalar_dset = scalars.create_dataset(name, data=val)
            scalar_dset.attrs["sample_varying"] = False
            scalar_dset.attrs["time_varying"] = False
            
        # Fields (t0)
        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = variable_field_names + constant_field_names
        
        for name in variable_field_names:
            if name == "damage":
                data = damage
            else:
                data = derived_variable_fields[name]
                
            # Expand batch dim (n_trajectories=1)
            data = data[None, ...]
            
            dset = t0.create_dataset(name, data=data, dtype=np.float32)
            dset.attrs["dim_varying"] = np.ones(n_spatial_dims, dtype=bool)
            dset.attrs["sample_varying"] = True
            dset.attrs["time_varying"] = True

        for name in constant_field_names:
            data = _build_constant_channel_like(
                damage[0],
                float(constant_channel_values[name]),
            )[..., 0]
            dset = t0.create_dataset(name, data=data, dtype=np.float32)
            dset.attrs["dim_varying"] = np.ones(n_spatial_dims, dtype=bool)
            dset.attrs["sample_varying"] = False
            dset.attrs["time_varying"] = False
            
        # t1, t2
        t1 = f.create_group("t1_fields")
        t1.attrs["field_names"] = []
        t2 = f.create_group("t2_fields")
        t2.attrs["field_names"] = []
        
    return {
        "n_steps": int(n_steps),
        "spatial_shape": list(spatial_shape),
        "fake_3d_enabled": bool(fake_3d_cfg.enabled),
        "fake_3d_mode": fake_3d_cfg.mode,
        "fake_3d_depth": int(fake_3d_cfg.depth),
        "source_axis_singleton": bool(fake_3d_cfg.enabled),
        "derived_variable_channels": list(
            name for name in variable_field_names if name != "damage"
        ),
        "variable_field_names": list(variable_field_names),
        "constant_field_names": list(constant_field_names),
    }


def _clear_generated_hdf5_files(directory: Path) -> None:
    for pattern in ("*.h5", "*.hdf5"):
        for path in directory.glob(pattern):
            if path.is_file():
                path.unlink()


def convert_hf_phase_field_subset(
    *,
    dataset_spec: DatasetSpec,
    dataset_dir: str | Path,
    converted_root: str | Path,
    fake_3d_cfg: Fake3DConfig,
    spatial_resize_cfg: SpatialResizeConfig | None,
    split_cfg: SplitConfig,
    derived_variable_channels: list[str] | None = None,
    variable_field_names: list[str] | None = None,
    constant_field_names: list[str] | None = None,
    constant_channel_values: dict[str, float] | None = None,
    time_crop_cfg: TimeCropConfig | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Convert phase-field HDF5 data into a local HDF5 cache for training.

    The generated cache contains canonical Walrus split names so downstream
    training can consume it without any phase-field-specific remapping:
    `data/train`, `data/valid`, and one JSONL manifest per split.
    """

    out_root = Path(converted_root).expanduser().resolve() / dataset_spec.dataset_id
    # Use "data" as per well structure
    data_dir = out_root / "data"
    out_train = data_dir / "train"
    out_valid = data_dir / "valid"
    out_train.mkdir(parents=True, exist_ok=True)
    out_valid.mkdir(parents=True, exist_ok=True)
    _clear_generated_hdf5_files(out_train)
    _clear_generated_hdf5_files(out_valid)

    sources = discover_sources(dataset_dir)

    train_manifest = out_root / "train_manifest.jsonl"
    valid_manifest = out_root / "valid_manifest.jsonl"
    summary_path = out_root / "summary.json"
    stale_channel_metadata_path = out_root / "channel_metadata.json"
    if stale_channel_metadata_path.exists():
        stale_channel_metadata_path.unlink()
    normalized_derived_channels = _normalize_derived_variable_channels(
        derived_variable_channels
    )

    variable_channel_names = (
        list(variable_field_names)
        if variable_field_names is not None
        else ["damage"] + normalized_derived_channels
    )
    if "damage" not in variable_channel_names:
        raise ValueError("variable_field_names must include 'damage'")
    if normalized_derived_channels and variable_channel_names != [
        "damage",
        *normalized_derived_channels,
    ]:
        raise ValueError(
            "When derived_variable_channels is set, variable_field_names must exactly "
            "match ['damage'] + derived_variable_channels"
        )
    constant_channel_names = list(constant_field_names or [])
    overlap = set(variable_channel_names) & set(constant_channel_names)
    if overlap:
        raise ValueError(
            "Variable and constant channel names must be disjoint; overlap: "
            + ", ".join(sorted(overlap))
        )
    channel_values = dict(constant_channel_values or {})
    missing_constant_values = [
        name for name in constant_channel_names if name not in channel_values
    ]
    if missing_constant_values:
        raise ValueError(
            "Missing constant channel values for: " + ", ".join(missing_constant_values)
        )
    derived_variable_channel_names = [
        name for name in variable_channel_names if name != "damage"
    ]
    crop_cfg = time_crop_cfg or TimeCropConfig()
    crop_details: list[dict[str, Any]] = []

    counters = {"train": 0, "valid": 0, "sources": len(sources), "samples_total": 0}
    source_details: list[dict[str, Any]] = []
    time_step_counts: list[int] = []
    time_durations: list[float] = []
    spatial_shape_counter: Counter[tuple[int, ...]] = Counter()

    with train_manifest.open("w", encoding="utf-8") as train_f, valid_manifest.open(
        "w", encoding="utf-8"
    ) as valid_f:
        for source in sources:
            source_sample_count = 0
            for uid, h5f in _iter_h5_handles(source):
                if max_samples is not None and counters["samples_total"] >= max_samples:
                    break

                damage, time_values = _extract_damage_series(h5f)
                damage, time_values, crop_metadata = crop_time_series(
                    damage,
                    time_values,
                    crop_cfg,
                )
                if damage.ndim < 3:
                    raise ValueError(
                        f"Expected at least [T,H,W] for damage, got shape {damage.shape}"
                    )
                if spatial_resize_cfg is not None:
                    damage = resize_spatial_field(damage, spatial_resize_cfg)
                if damage.ndim == 3:
                    damage = maybe_fake_3d(damage, fake_3d_cfg)

                derived_fields = _build_derived_variable_fields(
                    damage,
                    derived_variable_channel_names,
                )

                split_name = split_for_uid(uid, split_cfg)
                split_dir = out_train if split_name == "train" else out_valid
                split_file_index = counters[split_name]
                sample_name = f"sample_{split_file_index:07d}.hdf5"
                sample_path = split_dir / sample_name

                metadata = _write_sample_hdf5(
                    output_path=sample_path,
                    uid=uid,
                    dataset_spec=dataset_spec,
                    damage=damage,
                    derived_variable_fields=derived_fields,
                    variable_field_names=variable_channel_names,
                    constant_field_names=constant_channel_names,
                    constant_channel_values=channel_values,
                    time_values=time_values,
                    fake_3d_cfg=fake_3d_cfg,
                )
                manifest_entry = {
                    "sample_name": sample_name,
                    "uid": uid,
                    "source": str(source),
                    "dataset_id": dataset_spec.dataset_id,
                    "material": dataset_spec.material,
                    "loading": dataset_spec.loading,
                    "time_crop": crop_metadata,
                    **metadata,
                }
                target_manifest = train_f if split_name == "train" else valid_f
                target_manifest.write(json.dumps(manifest_entry) + "\n")

                counters[split_name] += 1
                counters["samples_total"] += 1
                source_sample_count += 1
                time_step_counts.append(int(len(time_values)))
                if len(time_values) > 0:
                    time_durations.append(float(time_values[-1] - time_values[0]))
                spatial_shape_counter.update([tuple(int(v) for v in damage.shape[1:])])
                crop_details.append({"uid": uid, **crop_metadata})

            if max_samples is not None and counters["samples_total"] >= max_samples:
                source_details.append(
                    {
                        "path": str(source),
                        "type": "archive" if source.name.endswith(".tar.gz") else "hdf5",
                        "size_bytes": int(source.stat().st_size),
                        "samples_converted": source_sample_count,
                    }
                )
                break
            source_details.append(
                {
                    "path": str(source),
                    "type": "archive" if source.name.endswith(".tar.gz") else "hdf5",
                    "size_bytes": int(source.stat().st_size),
                    "samples_converted": source_sample_count,
                }
            )

    unique_spatial_shapes = [
        {
            "shape": list(shape),
            "count": count,
        }
        for shape, count in sorted(
            spatial_shape_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    sample_stats = {
        "time_steps": {
            "min": min(time_step_counts) if time_step_counts else 0,
            "max": max(time_step_counts) if time_step_counts else 0,
            "mean": (
                sum(time_step_counts) / len(time_step_counts) if time_step_counts else 0.0
            ),
        },
        "time_duration": {
            "min": min(time_durations) if time_durations else 0.0,
            "max": max(time_durations) if time_durations else 0.0,
            "mean": (
                sum(time_durations) / len(time_durations) if time_durations else 0.0
            ),
        },
        "spatial_shapes": unique_spatial_shapes,
    }

    summary = {
        "dataset_id": dataset_spec.dataset_id,
        "output_root": str(out_root),
        "source_dir": str(Path(dataset_dir).expanduser().resolve()),
        "sources_scanned": counters["sources"],
        "samples_total": counters["samples_total"],
        "samples_train": counters["train"],
        "samples_valid": counters["valid"],
        "fake_3d": {
            "enabled": fake_3d_cfg.enabled,
            "mode": fake_3d_cfg.mode,
            "depth": fake_3d_cfg.depth,
            "source_axis_singleton": bool(fake_3d_cfg.enabled),
        },
        "derived_variable_channels": derived_variable_channel_names,
        "variable_field_names": variable_channel_names,
        "constant_field_names": constant_channel_names,
        "time_crop": {
            "requested_start_index": int(crop_cfg.start_index),
            "requested_start_time": (
                None if crop_cfg.start_time is None else float(crop_cfg.start_time)
            ),
            "samples": crop_details,
        },
        "source_details": source_details,
        "sample_statistics": sample_stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

from __future__ import annotations

import os
import re
from pathlib import Path
import shutil
from typing import Any, Callable, Iterable
from datetime import datetime

from omegaconf import DictConfig, OmegaConf, open_dict
import torch

from walrus_tusk.core.artifacts import find_manifest, load_manifest, resolve_manifest_artifact_path
from walrus_tusk.core.checkpoints import normalize_checkpoint_path, validate_checkpoint_dir
from walrus_tusk.core.rollout_visualization import rollout_visualization_formats

import walrus.train as walrus_train_module


def _default_log(message: str) -> None:
    print(f"[rollout] {message}", flush=True)


def render_rollout_visuals(**kwargs: Any) -> list[Path]:
    from walrus_tusk.api import render_rollout_visuals as api_render_rollout_visuals

    return api_render_rollout_visuals(**kwargs)


def _normalized_visualization_formats(formats: Iterable[str] | None) -> set[str]:
    if formats is None:
        return set()
    return {str(fmt).lower() for fmt in formats}


def rollout_visualization_config(
    *,
    generate_visualizations: bool,
    format_override: str | None,
    inference_cfg: dict[str, Any],
    field_override: str | None,
) -> tuple[set[str], str | None]:
    """Resolve rollout visualization formats and field.

    The field is None when not configured; it then resolves to the first variable
    field when rendering.
    """
    raw_field = field_override or inference_cfg.get("visualization_field")
    field = str(raw_field) if raw_field else None
    if not generate_visualizations:
        return set(), field
    raw_format = format_override or inference_cfg.get("rollout_visualization_format")
    if raw_format is None:
        raw_format = "mp4"
    formats = rollout_visualization_formats({"rollout_visualization_format": raw_format})
    return formats, field


def _resolve_rollout_paths(
    *,
    checkpoint_path: str | Path,
    manifest_path: str | Path | None,
    effective_config_path: str | Path | None,
    output_dir: str | Path | None,
) -> tuple[Path, Path, Path, Path]:
    checkpoint_dir = normalize_checkpoint_path(checkpoint_path)
    validate_checkpoint_dir(checkpoint_dir)

    if manifest_path is not None:
        resolved_manifest_path = Path(manifest_path).expanduser().resolve()
    else:
        resolved_manifest_path = find_manifest(checkpoint_dir)
        if resolved_manifest_path is None:
            raise ValueError(
                "Rollout requires a walrus_tusk_manifest.yaml sidecar or explicit manifest_path"
            )

    manifest = load_manifest(resolved_manifest_path)
    manifest["manifest_path"] = str(resolved_manifest_path)

    if effective_config_path is not None:
        resolved_effective_config_path = Path(effective_config_path).expanduser().resolve()
    else:
        resolved_effective_config_path = resolve_manifest_artifact_path(
            manifest,
            manifest_path=resolved_manifest_path,
            path_keys=("effective_config", "effective_walrus_config", "walrus_config"),
            legacy_keys=(
                "effective_config_path",
                "effective_walrus_config_path",
                "walrus_config_path",
            ),
            default_filenames=("effective_config.yaml",),
        )

    if output_dir is not None:
        resolved_output_dir = Path(output_dir).expanduser().resolve()
    else:
        try:
            experiment_dir = resolve_manifest_artifact_path(
                manifest,
                manifest_path=resolved_manifest_path,
                path_keys=("experiment_dir",),
                legacy_keys=("experiment_dir",),
                default_filenames=(),
                must_exist=False,
            )
        except ValueError:
            experiment_dir = resolved_manifest_path.parent
        resolved_output_dir = experiment_dir / "rollout"

    return (
        checkpoint_dir,
        resolved_manifest_path,
        resolved_effective_config_path,
        resolved_output_dir,
    )


def _slugify_path_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "dataset"


def _rollout_dataset_label(
    *,
    dataset_id: str | None,
    dataset_path: str | Path | None,
) -> str:
    if dataset_path is not None:
        dataset_path_obj = Path(dataset_path)
        if dataset_path_obj.is_file() and dataset_path_obj.suffix:
            source_name = dataset_path_obj.stem
        else:
            source_name = dataset_path_obj.name or dataset_path_obj.parent.name
    else:
        source_name = "dataset"
    dataset_part = _slugify_path_component(dataset_id or "dataset")
    source_part = _slugify_path_component(source_name)
    if source_part == dataset_part:
        return dataset_part
    return f"{dataset_part}_{source_part}"


def _unique_rollout_output_dir(
    *,
    base_output_dir: Path,
    dataset_id: str | None,
    dataset_path: str | Path | None,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = _rollout_dataset_label(dataset_id=dataset_id, dataset_path=dataset_path)
    candidate = base_output_dir / f"{label}_{timestamp}"
    if not candidate.exists():
        return candidate
    suffix = 1
    while True:
        numbered = base_output_dir / f"{label}_{timestamp}_{suffix:02d}"
        if not numbered.exists():
            return numbered
        suffix += 1


def _default_rollout_dataset_id(walrus_cfg: DictConfig) -> str:
    configured_dataset_id = walrus_cfg.get("data", {}).get("wandb_data_name")
    if isinstance(configured_dataset_id, str) and configured_dataset_id:
        return configured_dataset_id
    well_dataset_info = walrus_cfg.get("data", {}).get("module_parameters", {}).get(
        "well_dataset_info", {}
    )
    if isinstance(well_dataset_info, dict) and len(well_dataset_info) == 1:
        key = next(iter(well_dataset_info))
        return str(key)
    raise ValueError(
        "Rollout dataset_id could not be resolved from the saved Walrus config. "
        "Provide an explicit dataset_id override."
    )


def _apply_rollout_data_overrides(
    *,
    walrus_cfg: DictConfig,
    dataset_path: str | Path | None,
    dataset_id: str | None,
    well_base_path: str | Path | None,
) -> str | None:
    resolved_dataset_id = dataset_id or _default_rollout_dataset_id(walrus_cfg)
    with open_dict(walrus_cfg):
        walrus_cfg.data.wandb_data_name = resolved_dataset_id
        if well_base_path is not None:
            walrus_cfg.data.well_base_path = str(Path(well_base_path).expanduser().resolve())
        if dataset_path is not None:
            module_parameters = walrus_cfg.data.get("module_parameters")
            if not isinstance(module_parameters, DictConfig):
                raise ValueError("Saved Walrus config must define data.module_parameters for rollout.")
            well_dataset_info = module_parameters.get("well_dataset_info")
            if well_dataset_info is None:
                walrus_cfg.data.module_parameters.well_dataset_info = {}
                well_dataset_info = walrus_cfg.data.module_parameters.well_dataset_info
            if not isinstance(well_dataset_info, DictConfig):
                raise ValueError("Saved Walrus config data.module_parameters.well_dataset_info must be a mapping.")
            dataset_entry = well_dataset_info.get(resolved_dataset_id)
            if dataset_entry is None:
                walrus_cfg.data.module_parameters.well_dataset_info[resolved_dataset_id] = {}
                dataset_entry = walrus_cfg.data.module_parameters.well_dataset_info[resolved_dataset_id]
            if not isinstance(dataset_entry, DictConfig):
                raise ValueError(
                    "Saved Walrus config well_dataset_info entries must be mappings."
                )
            dataset_entry.path = str(Path(dataset_path).expanduser().resolve())
    return resolved_dataset_id


def _is_well_dataset_root(path: Path) -> bool:
    data_dir = path / "data"
    return data_dir.is_dir() and any((data_dir / split).is_dir() for split in ("train", "valid", "test"))


def _link_or_copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        try:
            if destination.resolve() == source.resolve():
                return
        except FileNotFoundError:
            pass
        destination.unlink()
    try:
        destination.symlink_to(source)
    except OSError:
        try:
            if destination.exists() and destination.resolve() == source.resolve():
                return
        except FileNotFoundError:
            pass
        shutil.copy2(source, destination)


def _materialize_rollout_dataset_root(
    *,
    dataset_path: str | Path,
    output_dir: Path,
    dataset_id: str | None,
) -> Path:
    source = Path(dataset_path).expanduser().resolve()
    if source.is_file():
        synthetic_root = output_dir / "_dataset_override" / _rollout_dataset_label(
            dataset_id=dataset_id,
            dataset_path=source,
        )
        file_name = source.name
        for split in ("train", "valid", "test"):
            _link_or_copy_file(source, synthetic_root / "data" / split / file_name)
        return synthetic_root.resolve()

    if source.is_dir():
        if _is_well_dataset_root(source):
            return source

        hdf5_files = sorted(
            child for child in source.iterdir() if child.is_file() and child.suffix.lower() in {".h5", ".hdf5"}
        )
        if hdf5_files:
            synthetic_root = output_dir / "_dataset_override" / _rollout_dataset_label(
                dataset_id=dataset_id,
                dataset_path=source,
            )
            for split in ("train", "valid", "test"):
                for file_path in hdf5_files:
                    _link_or_copy_file(file_path, synthetic_root / "data" / split / file_path.name)
            return synthetic_root.resolve()

    raise ValueError(
        "Rollout dataset_path must be either a Well dataset root, a directory of HDF5 files, "
        f"or a single HDF5 file. Received: {source}"
    )


def rollout(
    *,
    checkpoint_path: str | Path,
    manifest_path: str | Path | None = None,
    effective_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_rollout_steps: int | None = None,
    dataset_path: str | Path | None = None,
    dataset_id: str | None = None,
    well_base_path: str | Path | None = None,
    generate_visualizations: bool = False,
    visualization_formats: Iterable[str] | None = None,
    visualization_field: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log_fn = log or _default_log
    checkpoint_dir, resolved_manifest_path, resolved_effective_config_path, resolved_output_dir = (
        _resolve_rollout_paths(
            checkpoint_path=checkpoint_path,
            manifest_path=manifest_path,
            effective_config_path=effective_config_path,
            output_dir=output_dir,
        )
    )
    manifest = load_manifest(resolved_manifest_path)
    manifest["manifest_path"] = str(resolved_manifest_path)
    walrus_cfg = OmegaConf.load(resolved_effective_config_path)
    if not isinstance(walrus_cfg, DictConfig):
        raise ValueError(f"Expected Walrus DictConfig at {resolved_effective_config_path}")

    resolved_dataset_id = _apply_rollout_data_overrides(
        walrus_cfg=walrus_cfg,
        dataset_path=dataset_path,
        dataset_id=dataset_id,
        well_base_path=well_base_path,
    )
    if output_dir is None:
        resolved_output_dir = _unique_rollout_output_dir(
            base_output_dir=resolved_output_dir,
            dataset_id=resolved_dataset_id,
            dataset_path=dataset_path,
        )

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    materialized_dataset_path = dataset_path
    if dataset_path is not None:
        materialized_dataset_path = _materialize_rollout_dataset_root(
            dataset_path=dataset_path,
            output_dir=resolved_output_dir,
            dataset_id=resolved_dataset_id,
        )
        _apply_rollout_data_overrides(
            walrus_cfg=walrus_cfg,
            dataset_path=materialized_dataset_path,
            dataset_id=resolved_dataset_id,
            well_base_path=well_base_path,
        )
    with open_dict(walrus_cfg):
        walrus_cfg.validation_mode = True
        walrus_cfg.finetune = False
        walrus_cfg.folder_override = str(resolved_output_dir)
        walrus_cfg.checkpoint_override = str(checkpoint_dir)
        walrus_cfg.checkpoint.load_checkpoint_path = str(checkpoint_dir)
        walrus_cfg.checkpoint.coalesced_checkpoint_path = None
        walrus_cfg.checkpoint.prioritize_resume = False
        if generate_visualizations:
            walrus_cfg.trainer.dump_prediction_to_disk = True

        rollout_checkpoint_dir = resolved_output_dir / "checkpoints"
        walrus_cfg.checkpoint.save_dir = str(rollout_checkpoint_dir)
        if max_rollout_steps is not None:
            walrus_cfg.trainer.max_rollout_steps = max_rollout_steps
            walrus_cfg.data.module_parameters.max_rollout_steps = max_rollout_steps

    torch.set_float32_matmul_precision("high")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_distributed = (
        walrus_cfg.distribution.distribution_type.upper() != "LOCAL" and world_size > 1
    )
    device_mesh = walrus_train_module.configure_distribution(walrus_cfg)
    (
        walrus_cfg,
        experiment_name,
        experiment_folder,
        _checkpoint_folder,
        _artifact_folder,
        viz_folder,
        old_field_index_map,
    ) = walrus_train_module.configure_experiment(walrus_cfg, rank, is_distributed)

    with open_dict(walrus_cfg):
        rollout_checkpoint_dir = resolved_output_dir / "checkpoints"
        walrus_cfg.checkpoint.save_dir = str(rollout_checkpoint_dir)
        if str(walrus_cfg.checkpoint.load_checkpoint_path) != str(checkpoint_dir):
            raise RuntimeError(
                "Rollout checkpoint load path changed during experiment setup; "
                f"expected {checkpoint_dir}, got {walrus_cfg.checkpoint.load_checkpoint_path}"
            )
        walrus_cfg.checkpoint.prioritize_resume = False

    logger_cfg = walrus_cfg.get("logger", {})
    wandb_enabled = bool(logger_cfg.get("wandb", False))
    if rank == 0 and wandb_enabled:
        config_for_wandb = OmegaConf.to_container(walrus_cfg, resolve=True)
        config_for_wandb["world_size"] = world_size
        config_for_wandb["global_batch_size"] = (
            int(walrus_cfg.data.module_parameters.batch_size) * world_size
        ) * int(walrus_cfg.trainer.grad_acc_steps)
    try:
        if rank == 0 and wandb_enabled:
            walrus_train_module.wandb.init(
                project=str(logger_cfg.get("wandb_project_name", "walrus")),
                group=f"{walrus_cfg.data.wandb_data_name}",
                config=config_for_wandb,
                name=experiment_name,
            )
        walrus_train_module.train(
            walrus_cfg,
            experiment_name,
            experiment_folder,
            viz_folder,
            old_field_index_map,
            world_size,
            rank,
            local_rank,
            device_mesh=device_mesh,
        )
    finally:
        if rank == 0 and wandb_enabled:
            walrus_train_module.wandb.finish()

    rendered_visualizations: list[Path] = []
    if rank == 0 and generate_visualizations:
        try:
            rendered_visualizations = render_rollout_visuals(
                output_dir=resolved_output_dir,
                manifest=manifest,
                visualization_formats=_normalized_visualization_formats(visualization_formats),
                visualization_field=visualization_field,
                log=log_fn,
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError, IndexError) as exc:
            log_fn(f"Warning: visualization failed: {exc}")

    result = {
        "checkpoint_path": str(checkpoint_dir),
        "manifest_path": str(resolved_manifest_path),
        "effective_config_path": str(resolved_effective_config_path),
        "output_dir": str(resolved_output_dir),
        "max_rollout_steps": max_rollout_steps,
    }
    if dataset_path is not None:
        result["dataset_path"] = str(Path(dataset_path).expanduser().resolve())
        result["resolved_dataset_root"] = str(Path(materialized_dataset_path).expanduser().resolve())
    if resolved_dataset_id is not None:
        result["dataset_id"] = resolved_dataset_id
    if well_base_path is not None:
        result["well_base_path"] = str(Path(well_base_path).expanduser().resolve())
    if rendered_visualizations:
        result["visualization_paths"] = [str(path) for path in rendered_visualizations]
    return result


run_rollout_from_checkpoint = rollout

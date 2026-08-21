from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Iterable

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
) -> tuple[set[str], str]:
    field = field_override or inference_cfg.get("visualization_field") or "damage"
    if not generate_visualizations:
        return set(), str(field)
    raw_format = format_override or inference_cfg.get("rollout_visualization_format")
    if raw_format is None:
        raw_format = "mp4"
    formats = rollout_visualization_formats({"rollout_visualization_format": raw_format})
    return formats, str(field)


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


def run_rollout_from_checkpoint(
    *,
    checkpoint_path: str | Path,
    manifest_path: str | Path | None = None,
    effective_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_rollout_steps: int | None = None,
    generate_visualizations: bool = False,
    visualization_formats: Iterable[str] | None = None,
    visualization_field: str = "damage",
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

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    with open_dict(walrus_cfg):
        walrus_cfg.validation_mode = True
        walrus_cfg.finetune = True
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
    if rendered_visualizations:
        result["visualization_paths"] = [str(path) for path in rendered_visualizations]
    return result

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict
import torch

from walrus_tusk.core.rollout_visualization import (
    render_walrus_dump_visualizations,
    rollout_visualization_formats,
)

import walrus.train as walrus_train_module


def _log(message: str) -> None:
    print(f"[rollout] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Run Walrus validation-style rollout")
    parser.add_argument("--config", required=True, help="Rollout YAML or fine-tune user YAML")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--manifest-path", "--training-manifest-path", dest="manifest_path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-rollout-steps", type=int, default=None)
    parser.add_argument(
        "--generate-rollout-visuals",
        action="store_true",
        help="Render videos from the rollout prediction dumps after validation.",
    )
    parser.add_argument(
        "--rollout-visualization-format",
        choices=["none", "gif", "mp4", "both"],
        default=None,
        help="Video format to render when rollout visualizations are enabled.",
    )
    parser.add_argument(
        "--visualization-field",
        default=None,
        help="Manifest variable field to visualize. Defaults to inference.visualization_field or damage.",
    )
    return parser


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for rollout configs.") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config {path}")
    return data


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"walrus-tusk manifest not found: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = _load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in manifest: {path}")
    return data


def _inference_config(config_path: Path) -> dict[str, Any]:
    cfg = _load_yaml(config_path)
    inference_cfg = cfg.get("inference", {})
    if not isinstance(inference_cfg, dict):
        return {}
    return inference_cfg


def _find_manifest(checkpoint_path: Path) -> Path | None:
    roots = [checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent]
    roots.extend(checkpoint_path.resolve().parents)
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for name in ("walrus_tusk_manifest.yaml", "walrus_tusk_manifest.yml", "walrus_tusk_manifest.json"):
            candidate = root / name
            if candidate.exists():
                return candidate
    return None


def _resolve_inputs(
    *,
    config_path: Path,
    checkpoint_path_override: str | None,
    manifest_path_override: str | None,
    output_dir_override: str | None,
    max_rollout_steps_override: int | None,
) -> tuple[Path, Path, Path | None, int | None]:
    inference_cfg = _inference_config(config_path)
    checkpoint_raw = checkpoint_path_override or inference_cfg.get("checkpoint_path")
    if not isinstance(checkpoint_raw, str) or not checkpoint_raw:
        raise ValueError("Rollout requires --checkpoint-path or inference.checkpoint_path")
    checkpoint_path = Path(checkpoint_raw).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Rollout checkpoint path does not exist: {checkpoint_path}")
    manifest_raw = manifest_path_override or inference_cfg.get("manifest_path") or inference_cfg.get("training_manifest_path")
    manifest_path = Path(manifest_raw).expanduser().resolve() if isinstance(manifest_raw, str) and manifest_raw else _find_manifest(checkpoint_path)
    if manifest_path is None:
        raise ValueError("Rollout requires a walrus_tusk_manifest.yaml sidecar or --manifest-path")
    output_dir_raw = output_dir_override or inference_cfg.get("output_dir")
    output_dir = Path(output_dir_raw).expanduser().resolve() if isinstance(output_dir_raw, str) and output_dir_raw else None
    max_rollout_steps = max_rollout_steps_override or inference_cfg.get("max_rollout_steps")
    return (
        checkpoint_path,
        manifest_path,
        output_dir,
        int(max_rollout_steps) if max_rollout_steps is not None else None,
    )


def _generate_visualizations_enabled(
    *,
    inference_cfg: dict[str, Any],
    generate_visuals_override: bool | None,
) -> bool:
    if generate_visuals_override is not None:
        return generate_visuals_override
    if "generate_rollout_visuals" in inference_cfg:
        return bool(inference_cfg["generate_rollout_visuals"])
    return bool(inference_cfg.get("generate_visualizations", False))


def _visualization_config(
    *,
    inference_cfg: dict[str, Any],
    format_override: str | None,
    field_override: str | None,
    generate_visualizations: bool,
) -> tuple[set[str], str]:
    field = field_override or inference_cfg.get("visualization_field") or "damage"
    if not generate_visualizations:
        return set(), str(field)
    raw_format = format_override or inference_cfg.get("rollout_visualization_format")
    if raw_format is None:
        raw_format = "mp4"
    formats = rollout_visualization_formats({"rollout_visualization_format": raw_format})
    return formats, str(field)


def _checkpoint_dir_from_path(checkpoint_path: Path) -> Path:
    return checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent


def _validate_checkpoint_dir(checkpoint_dir: Path) -> None:
    metadata_path = checkpoint_dir / "metadata.pt"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Rollout checkpoint directory is missing metadata.pt; "
            f"refusing to validate from an incomplete checkpoint: {checkpoint_dir}"
        )
    full_checkpoint_path = checkpoint_dir / "full_checkpoint.pt"
    dcp_metadata_path = checkpoint_dir / ".metadata"
    if not full_checkpoint_path.exists() and not dcp_metadata_path.exists():
        raise FileNotFoundError(
            "Rollout checkpoint directory has no full_checkpoint.pt or DCP .metadata; "
            f"refusing to validate from an incomplete checkpoint: {checkpoint_dir}"
        )


def run_rollout(
    *,
    config_path: Path,
    checkpoint_path_override: str | None = None,
    training_manifest_override: str | None = None,
    manifest_path_override: str | None = None,
    output_dir_override: str | None = None,
    max_rollout_steps_override: int | None = None,
    generate_visuals_override: bool | None = None,
    rollout_visualization_format_override: str | None = None,
    visualization_field_override: str | None = None,
    **_unused: Any,
) -> dict[str, Any]:
    inference_cfg = _inference_config(config_path)
    generate_visualizations = _generate_visualizations_enabled(
        inference_cfg=inference_cfg,
        generate_visuals_override=generate_visuals_override,
    )
    visualization_formats, visualization_field = _visualization_config(
        inference_cfg=inference_cfg,
        format_override=rollout_visualization_format_override,
        field_override=visualization_field_override,
        generate_visualizations=generate_visualizations,
    )
    checkpoint_path, manifest_path, output_dir, max_rollout_steps = _resolve_inputs(
        config_path=config_path,
        checkpoint_path_override=checkpoint_path_override,
        manifest_path_override=manifest_path_override or training_manifest_override,
        output_dir_override=output_dir_override,
        max_rollout_steps_override=max_rollout_steps_override,
    )
    manifest = _load_manifest(manifest_path)
    requested_outputs = None
    try:
        requested_outputs = manifest.get("outputs", {}).get("return_fields")
    except Exception:
        requested_outputs = None
    effective_config = manifest.get("effective_config_path") or manifest.get("walrus_config_path")
    if not isinstance(effective_config, str) or not effective_config:
        raise ValueError("Manifest must include effective_config_path or walrus_config_path")
    walrus_cfg = OmegaConf.load(Path(effective_config).expanduser().resolve())
    if not isinstance(walrus_cfg, DictConfig):
        raise ValueError(f"Expected Walrus DictConfig at {effective_config}")
    if output_dir is None:
        output_dir = Path(str(manifest.get("experiment_dir", checkpoint_path.parent))).resolve() / "rollout"
    if requested_outputs:
        _log(f"requested return_fields from manifest: {requested_outputs}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open_dict(walrus_cfg):
        walrus_cfg.validation_mode = True   # limits walrus to validation mode, calls validate() instead of train()
        walrus_cfg.finetune = True          # forces checkpoint loading
        walrus_cfg.folder_override = str(output_dir)
        checkpoint_dir = _checkpoint_dir_from_path(checkpoint_path)
        _validate_checkpoint_dir(checkpoint_dir)
        walrus_cfg.checkpoint_override = str(checkpoint_dir)
        walrus_cfg.checkpoint.load_checkpoint_path = str(checkpoint_dir)    # forces checkpoint loading
        walrus_cfg.checkpoint.coalesced_checkpoint_path = None
        walrus_cfg.checkpoint.prioritize_resume = False                     # avoid resuming training
        if generate_visualizations:
            walrus_cfg.trainer.dump_prediction_to_disk = True

        # Update save_dir to the output directory's checkpoints subdirectory
        # to avoid conflicts with the training checkpoint path
        rollout_checkpoint_dir = output_dir / "checkpoints"
        walrus_cfg.checkpoint.save_dir = str(rollout_checkpoint_dir)
        if max_rollout_steps is not None:
            walrus_cfg.trainer.max_rollout_steps = max_rollout_steps
            walrus_cfg.data.module_parameters.max_rollout_steps = max_rollout_steps

    torch.set_float32_matmul_precision("high")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_distributed = walrus_cfg.distribution.distribution_type.upper() != "LOCAL" and world_size > 1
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

    # After configure_experiment, update checkpoint save_dir to avoid file conflicts
    # configure_experiment may have modified the checkpoint config, so we override it here
    with open_dict(walrus_cfg):
        rollout_checkpoint_dir = output_dir / "checkpoints"
        walrus_cfg.checkpoint.save_dir = str(rollout_checkpoint_dir)
        expected_checkpoint_dir = _checkpoint_dir_from_path(checkpoint_path)
        if str(walrus_cfg.checkpoint.load_checkpoint_path) != str(expected_checkpoint_dir):
            raise RuntimeError(
                "Rollout checkpoint load path changed during experiment setup; "
                f"expected {expected_checkpoint_dir}, got {walrus_cfg.checkpoint.load_checkpoint_path}"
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
            rendered_visualizations = render_walrus_dump_visualizations(
                output_dir=output_dir,
                manifest=manifest,
                visualization_formats=visualization_formats,
                visualization_field=visualization_field,
                default_channel_on_missing_fields=True,
                log=_log,
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError, IndexError) as exc:
            _log(f"Warning: visualization failed: {exc}")

    result = {
        "checkpoint_path": str(checkpoint_path),
        "manifest_path": str(manifest_path),
        "effective_config_path": str(effective_config),
        "output_dir": str(output_dir),
        "max_rollout_steps": max_rollout_steps,
    }
    if rendered_visualizations:
        result["visualization_paths"] = [str(path) for path in rendered_visualizations]
    return result


def main() -> None:
    args = build_parser().parse_args()
    result = run_rollout(
        config_path=Path(args.config),
        checkpoint_path_override=args.checkpoint_path,
        manifest_path_override=args.manifest_path,
        output_dir_override=args.output_dir,
        max_rollout_steps_override=args.max_rollout_steps,
        generate_visuals_override=True if args.generate_rollout_visuals else None,
        rollout_visualization_format_override=args.rollout_visualization_format,
        visualization_field_override=args.visualization_field,
    )
    print("Rollout validation complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.core.rendering import render_walrus_config
from walrus_tusk.core.artifacts import resolve_manifest_artifact_path
from walrus_tusk.core.config import _load_yaml
from walrus_tusk.api import render_rollout_visuals
from walrus_tusk.core.rollout_visualization import (
    render_rollout_npz_visualizations,
    rollout_visualization_formats,
    run_post_train_rollout_enabled,
)
from walrus_tusk.core.training_adapter import (
    run_walrus_dry_run,
    run_walrus_training,
)
from walrus_tusk.core.rollout_runner import run_rollout_from_checkpoint


def _log(message: str) -> None:
    print(f"[finetune] {message}", flush=True)


def _pipeline_config(experiment_cfg: dict[str, Any]) -> dict[str, Any]:
    pipeline_cfg = experiment_cfg.get("pipeline", {})
    if pipeline_cfg is None:
        return {}
    if not isinstance(pipeline_cfg, dict):
        raise ValueError("Config field 'pipeline' must be a mapping")
    return pipeline_cfg


def _finetune_visualization_source(finetune_result: dict[str, Any]) -> dict[str, Any]:
    manifest_path_raw = finetune_result.get("manifest_path")
    if not isinstance(manifest_path_raw, str) or not manifest_path_raw:
        return {}

    manifest_path = Path(manifest_path_raw).expanduser().resolve()
    try:
        manifest = _load_yaml(manifest_path)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        _log(f"Warning: could not read manifest for training visualizations: {exc}")
        return {}

    manifest["manifest_path"] = str(manifest_path)
    try:
        experiment_dir = resolve_manifest_artifact_path(
            manifest,
            manifest_path=manifest_path,
            path_keys=("experiment_dir",),
            legacy_keys=("experiment_dir",),
            must_exist=False,
        )
    except ValueError:
        experiment_dir = manifest_path.parent
    return {
        "manifest_path": str(manifest_path),
        "output_dir": str(experiment_dir),
    }


def _render_walrus_dump_visualizations(
    *,
    rollout_result: dict[str, Any],
    visualization_formats: set[str],
    visualization_field: str | None,
) -> bool:
    output_dir_raw = rollout_result.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        _log("Warning: rollout output directory missing, visualization skipped")
        return False

    output_dir = Path(output_dir_raw).expanduser().resolve()
    manifest_path_raw = rollout_result.get("manifest_path")
    manifest = None
    if isinstance(manifest_path_raw, str) and manifest_path_raw:
        manifest_path = Path(manifest_path_raw).expanduser().resolve()
        manifest = _load_yaml(manifest_path)
        manifest["manifest_path"] = str(manifest_path)
    return bool(
        render_rollout_visuals(
            output_dir=output_dir,
            manifest=manifest,
            visualization_formats=visualization_formats,
            visualization_field=visualization_field,
            log=_log,
        )
    )


def _resolved_visualization_field(pipeline_cfg: dict[str, Any], walrus_cfg: Any) -> str | None:
    """Configured visualization field, else the first variable field of the rendered config."""

    configured = pipeline_cfg.get("visualization_field")
    if configured:
        return str(configured)
    try:
        names = list(walrus_cfg.data.variable_field_names)
    except (AttributeError, KeyError, TypeError):
        return None
    return str(names[0]) if names else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Run Walrus fine-tuning")
    parser.add_argument("--config", required=True, help="Single walrus-tusk experiment YAML")
    parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_finetune(
    *,
    config_path: Path,
    distribution: str | None = None,
    max_train_steps: int | None = None,
    dry_run: bool = False,
) -> dict:
    rendered = render_walrus_config(
        config_path=config_path,
        distribution=distribution,
        max_train_steps=max_train_steps,
    )
    resolved = rendered.resolved
    _log(f"loaded user config: {resolved.user_config_path}")
    _log(f"using base config: {resolved.base_config_path}")
    if dry_run:
        _log("validated config without instantiating the model")
        return run_walrus_dry_run(
            resolved=resolved,
            walrus_cfg=rendered.walrus_cfg,
            adapter_metadata=rendered.adapter_metadata,
        )

    pipeline_cfg = _pipeline_config(resolved.experiment_cfg)
    run_post_train_rollout = run_post_train_rollout_enabled(pipeline_cfg)
    generate_rollout_visuals_after_train = bool(
        pipeline_cfg.get("generate_rollout_visuals_after_train", True)
    )
    visualization_field = _resolved_visualization_field(pipeline_cfg, rendered.walrus_cfg)
    visualization_formats = rollout_visualization_formats(pipeline_cfg)

    _log("handing off to Walrus Trainer")
    finetune_result = run_walrus_training(
        resolved=resolved,
        walrus_cfg=rendered.walrus_cfg,
        adapter_metadata=rendered.adapter_metadata,
        old_field_index_map=rendered.old_field_index_map,
    )

    rollout_result: dict[str, Any] = {}
    visualization_source_result: dict[str, Any] = {}
    if run_post_train_rollout:
        _log("starting post-train rollout/validation phase")
        rollout_result = run_rollout_from_checkpoint(
            checkpoint_path=str(finetune_result.get("checkpoint_path")),
            manifest_path=finetune_result.get("manifest_path"),
        )
        visualization_source_result = rollout_result
        _log("post-train rollout complete")
    else:
        visualization_source_result = _finetune_visualization_source(finetune_result)

    if not generate_rollout_visuals_after_train:
        _log("skipping visualization step")
        return {**finetune_result, **rollout_result}

    _log("starting post-train visualization phase")
    try:
        inference_cfg = resolved.experiment_cfg.get("inference", {})
        if not isinstance(inference_cfg, dict):
            inference_cfg = {}
        output_npz = inference_cfg.get("output_npz")
        if not output_npz:
            if not visualization_formats:
                _log("no rollout visualization format requested")
                return {**finetune_result, **rollout_result}
            if _render_walrus_dump_visualizations(
                rollout_result=visualization_source_result,
                visualization_formats=visualization_formats,
                visualization_field=visualization_field,
            ):
                _log("visualization complete")
            else:
                _log(
                    "Warning: 'inference.output_npz' not set and no Walrus dumps were rendered, visualization skipped"
                )
            return {**finetune_result, **rollout_result}

        input_npz_path = Path(str(output_npz)).expanduser().resolve()
        if not input_npz_path.exists():
            _log(f"Warning: rollout NPZ not found at {input_npz_path}, visualization skipped")
            return {**finetune_result, **rollout_result}

        viz_output_dir = input_npz_path.with_suffix("")
        viz_report = render_rollout_npz_visualizations(
            input_npz_path=input_npz_path,
            field_name=visualization_field,
            output_dir=viz_output_dir,
            formats=visualization_formats,
        )
        _log(
            f"wrote {viz_report.get('png_count')} PNG frames to {viz_report.get('output_dir')}"
        )
        if "gif_path" in viz_report:
            _log(f"Wrote GIF to {viz_report['gif_path']}")
        if "mp4_path" in viz_report:
            _log(f"Wrote MP4 to {viz_report['mp4_path']}")
        _log("visualization complete")
    except (FileNotFoundError, OSError, RuntimeError, ValueError, IndexError) as exc:
        _log(f"Warning: visualization failed: {exc}")

    return {**finetune_result, **rollout_result}


def main() -> None:
    args = build_parser().parse_args()
    result = run_finetune(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        dry_run=args.dry_run,
    )
    print("Fine-tuning complete")
    for key in ("checkpoint_path", "manifest_path", "effective_config_path", "restart_config_path", "report_path"):
        print(f"{key}: {result.get(key)}")


if __name__ == "__main__":
    main()

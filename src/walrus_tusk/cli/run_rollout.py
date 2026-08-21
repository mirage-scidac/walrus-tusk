from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.core.config import _load_yaml
from walrus_tusk.core.rollout_runner import (
    rollout_visualization_config,
    run_rollout_from_checkpoint,
)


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


def _inference_config(config_path: Path) -> dict[str, Any]:
    cfg = _load_yaml(config_path)
    inference_cfg = cfg.get("inference", {})
    if not isinstance(inference_cfg, dict):
        return {}
    return inference_cfg


def _resolve_inputs(
    *,
    config_path: Path,
    checkpoint_path_override: str | None,
    manifest_path_override: str | None,
    output_dir_override: str | None,
    max_rollout_steps_override: int | None,
) -> tuple[Path, Path | None, Path | None, int | None]:
    inference_cfg = _inference_config(config_path)
    checkpoint_raw = checkpoint_path_override or inference_cfg.get("checkpoint_path")
    if not isinstance(checkpoint_raw, str) or not checkpoint_raw:
        raise ValueError("Rollout requires --checkpoint-path or inference.checkpoint_path")
    checkpoint_path = Path(checkpoint_raw).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Rollout checkpoint path does not exist: {checkpoint_path}")
    manifest_raw = manifest_path_override or inference_cfg.get("manifest_path") or inference_cfg.get("training_manifest_path")
    manifest_path = Path(manifest_raw).expanduser().resolve() if isinstance(manifest_raw, str) and manifest_raw else None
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
    return rollout_visualization_config(
        generate_visualizations=generate_visualizations,
        format_override=format_override,
        inference_cfg=inference_cfg,
        field_override=field_override,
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
    return run_rollout_from_checkpoint(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        output_dir=output_dir,
        max_rollout_steps=max_rollout_steps,
        generate_visualizations=generate_visualizations,
        visualization_formats=visualization_formats,
        visualization_field=visualization_field,
        log=_log,
    )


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

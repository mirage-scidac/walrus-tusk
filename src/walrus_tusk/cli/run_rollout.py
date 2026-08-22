from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.rollout_runner import (
    rollout_visualization_config,
    run_rollout_from_checkpoint,
)


def _log(message: str) -> None:
    print(f"[rollout] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Run Walrus validation-style rollout")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--manifest-path", "--training-manifest-path", dest="manifest_path", default=None)
    parser.add_argument("--effective-config-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dataset-path", required=True, help="Override the rollout dataset root or HDF5 path.")
    parser.add_argument("--dataset-id", default=None, help="Dataset id to pair with --dataset-path.")
    parser.add_argument("--well-base-path", default=None, help="Override the Walrus well_base_path for rollout.")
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
        default="damage",
        help="Manifest variable field to visualize. Defaults to damage.",
    )
    return parser


def _visualization_config(
    *,
    format_override: str | None,
    field_override: str | None,
    generate_visualizations: bool,
) -> tuple[set[str], str]:
    return rollout_visualization_config(
        generate_visualizations=generate_visualizations,
        format_override=format_override,
        inference_cfg={},
        field_override=field_override,
    )


def main() -> None:
    args = build_parser().parse_args()
    visualization_formats, resolved_visualization_field = _visualization_config(
        format_override=args.rollout_visualization_format,
        field_override=args.visualization_field,
        generate_visualizations=args.generate_rollout_visuals,
    )
    result = run_rollout_from_checkpoint(
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        manifest_path=(
            Path(args.manifest_path).expanduser().resolve()
            if args.manifest_path is not None
            else None
        ),
        effective_config_path=(
            Path(args.effective_config_path).expanduser().resolve()
            if args.effective_config_path is not None
            else None
        ),
        output_dir=Path(args.output_dir).expanduser().resolve() if args.output_dir is not None else None,
        dataset_path=Path(args.dataset_path).expanduser().resolve(),
        dataset_id=args.dataset_id,
        well_base_path=(
            Path(args.well_base_path).expanduser().resolve()
            if args.well_base_path is not None
            else None
        ),
        max_rollout_steps=args.max_rollout_steps,
        generate_visualizations=args.generate_rollout_visuals,
        visualization_formats=visualization_formats,
        visualization_field=resolved_visualization_field,
        log=_log,
    )
    print("Rollout validation complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

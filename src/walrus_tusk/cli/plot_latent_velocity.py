from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.cli._latent_event_args import add_event_arguments, event_from_args
from walrus_tusk.core.latent_events import EventSpec
from walrus_tusk.core.latent_velocity import plot_latent_velocity


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("embedding_files", nargs="+")
    parser.add_argument("--output", default=None, help="Output image path for the legacy per-config plot, e.g. velocity.png")
    parser.add_argument("--output-dir", default=None, help="Directory for aggregate/spaghetti velocity figures")
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=4,
        help="Maximum number of trajectories plotted per embedding file.",
    )
    parser.add_argument(
        "--initiation-column",
        default=None,
        help=(
            "Optional numeric column used with --initiation-threshold to draw "
            "vertical pre/post markers on the --output plot, e.g. <field>_max."
        ),
    )
    parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column (>=). Both flags are required for markers.",
    )
    parser.add_argument(
        "--spread",
        choices=["std", "minmax"],
        default="std",
        help="Band shown around each aggregate mean curve. Defaults to std.",
    )
    parser.add_argument("--window-start", type=float, default=20.0)
    parser.add_argument("--window-end", type=float, default=40.0)
    parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum trajectory window to keep. With --event-spec, "
            "this is interpreted as timesteps after the event."
        ),
    )
    parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        help="Output format for --output-dir figures. Can be repeated. Defaults to pdf.",
    )
    parser.add_argument(
        "--embedding-kind",
        choices=["all", "autoregressive", "teacher_forced"],
        default="autoregressive",
        help="Rows used to compute latent velocity. Defaults to autoregressive.",
    )
    add_event_arguments(parser, include_deprecated_align=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Plot latent step-to-step velocity")
    add_arguments(parser)
    return parser


def run_plot_latent_velocity(
    *,
    embedding_files: list[Path],
    output_path: Path | None = None,
    output_dir: Path | None = None,
    max_trajectories: int = 4,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
    event: EventSpec | None = None,
    spread: str = "std",
    window_start: float = 20.0,
    window_end: float = 40.0,
    formats: list[str] | None = None,
    embedding_kind: str = "autoregressive",
    max_trajectory_length: int | None = None,
) -> dict[str, Any]:
    return plot_latent_velocity(
        embedding_files=embedding_files,
        output_path=output_path,
        output_dir=output_dir,
        max_trajectories=max_trajectories,
        initiation_column=initiation_column,
        initiation_threshold=initiation_threshold,
        event=event,
        spread=spread,
        window_start=window_start,
        window_end=window_end,
        formats=formats or ["pdf"],
        embedding_kind=embedding_kind,
        max_trajectory_length=max_trajectory_length,
    )


def run_from_args(args: argparse.Namespace) -> dict[str, Any]:
    embedding_files = [Path(path).expanduser().resolve() for path in args.embedding_files]
    event = event_from_args(
        args,
        embedding_files=embedding_files,
        implicit_legacy=False,
        legacy_op=">=",
        legacy_requires_align=True,
    )
    return run_plot_latent_velocity(
        embedding_files=embedding_files,
        output_path=Path(args.output).expanduser().resolve() if args.output else None,
        output_dir=Path(args.output_dir).expanduser().resolve() if args.output_dir else None,
        max_trajectories=args.max_trajectories,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        event=event,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        embedding_kind=args.embedding_kind,
        max_trajectory_length=args.max_trajectory_length,
    )


def main() -> None:
    result = run_from_args(build_parser().parse_args())
    print("Latent velocity plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

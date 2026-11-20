from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.cli._latent_event_args import add_event_arguments, event_from_args
from walrus_tusk.core.latent_events import EventSpec
from walrus_tusk.core.latent_teacher_drift import plot_latent_teacher_drift


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "embedding_files",
        nargs="+",
        help="One or more .npz files produced by walrus-tusk extract-latents",
    )
    parser.add_argument("--output-dir", required=True, help="Directory where figures are written")
    parser.add_argument(
        "--normalization",
        choices=["raw", "teacher-norm", "teacher-step"],
        default="teacher-step",
        help=(
            "How to normalize latent_l2_to_teacher. teacher-step divides by each "
            "trajectory's average teacher-forced latent step size."
        ),
    )
    parser.add_argument(
        "--spread",
        choices=["std", "minmax"],
        default="std",
        help="Band shown around each mean curve. Defaults to std.",
    )
    parser.add_argument(
        "--time-axis",
        choices=["fraction", "timesteps"],
        default="fraction",
        help=(
            "x-axis for drift plots. fraction rescales each trajectory so 0 is "
            "the event (or its first timestep without --event-spec) and 1 is its "
            "final timestep. timesteps uses timesteps since the event, or raw "
            "timesteps without an event. Defaults to fraction."
        ),
    )
    parser.add_argument(
        "--window-start",
        type=float,
        default=None,
        help=(
            "Start of the post-event window for the summary plot, in --time-axis "
            "units. Defaults to 0.5 (fraction) or 20 (timesteps)."
        ),
    )
    parser.add_argument(
        "--window-end",
        type=float,
        default=None,
        help=(
            "End of the post-event window for the summary plot, in --time-axis "
            "units. Defaults to 1.0 (fraction) or 40 (timesteps)."
        ),
    )
    parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum number of timesteps after the event to keep. "
            "Requires --time-axis timesteps."
        ),
    )
    parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        help="Output format, e.g. pdf or png. Can be repeated. Defaults to pdf.",
    )
    parser.add_argument(
        "--no-raw-diagnostic",
        dest="include_raw_diagnostic",
        action="store_false",
        help="Skip the extra raw latent_l2_to_teacher aggregate when normalized.",
    )
    parser.add_argument(
        "--label",
        dest="labels",
        action="append",
        default=None,
        metavar="CONFIG_ID=LABEL",
        help=(
            "Legend label for a config_id; matplotlib mathtext is supported, e.g. "
            "--label 'my_config=$M_1$'. Can be repeated. "
            "Unlabeled configs use their config_id."
        ),
    )
    parser.set_defaults(include_raw_diagnostic=True)
    add_event_arguments(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Plot autoregressive latent drift from teacher-forced state"
    )
    add_arguments(parser)
    return parser


def _parse_labels(raw_labels: list[str] | None) -> dict[str, str]:
    labels: dict[str, str] = {}
    for raw in raw_labels or []:
        config_id, sep, label = raw.partition("=")
        if not sep or not config_id:
            raise ValueError(f"--label must look like CONFIG_ID=LABEL, got {raw!r}")
        labels[config_id] = label
    return labels


def run_plot_latent_teacher_drift(
    *,
    embedding_files: list[Path],
    output_dir: Path,
    event: EventSpec | None = None,
    normalization: str = "teacher-step",
    spread: str = "std",
    window_start: float | None = None,
    window_end: float | None = None,
    formats: list[str] | None = None,
    include_raw_diagnostic: bool = True,
    max_trajectory_length: int | None = None,
    time_axis: str = "fraction",
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    return plot_latent_teacher_drift(
        embedding_files=embedding_files,
        output_dir=output_dir,
        event=event,
        normalization=normalization,
        spread=spread,
        window_start=window_start,
        window_end=window_end,
        formats=formats or ["pdf"],
        include_raw_diagnostic=include_raw_diagnostic,
        max_trajectory_length=max_trajectory_length,
        time_axis=time_axis,
        labels=labels,
    )


def run_from_args(args: argparse.Namespace) -> dict[str, Any]:
    embedding_files = [Path(path).expanduser().resolve() for path in args.embedding_files]
    event = event_from_args(args, embedding_files=embedding_files, implicit_legacy=True)
    return run_plot_latent_teacher_drift(
        embedding_files=embedding_files,
        output_dir=Path(args.output_dir).expanduser().resolve(),
        event=event,
        normalization=args.normalization,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        include_raw_diagnostic=args.include_raw_diagnostic,
        max_trajectory_length=args.max_trajectory_length,
        time_axis=args.time_axis,
        labels=_parse_labels(args.labels),
    )


def main() -> None:
    result = run_from_args(build_parser().parse_args())
    print("Latent teacher-drift plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

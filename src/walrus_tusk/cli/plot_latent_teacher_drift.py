from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_teacher_drift import plot_latent_teacher_drift


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Plot autoregressive latent drift from teacher-forced state"
    )
    parser.add_argument(
        "embedding_files",
        nargs="+",
        help="One or more .npz files produced by walrus-tusk extract-latents",
    )
    parser.add_argument("--output-dir", required=True, help="Directory where figures are written")
    parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help="First delta_d_max greater than this value defines crack init.",
    )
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
        "--window-start",
        type=float,
        default=20.0,
        help="Start of the post-init relative-time window for summary plot.",
    )
    parser.add_argument(
        "--window-end",
        type=float,
        default=40.0,
        help="End of the post-init relative-time window for summary plot.",
    )
    parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help="Maximum number of timesteps after crack initiation to keep.",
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
    parser.set_defaults(include_raw_diagnostic=True)
    return parser


def run_plot_latent_teacher_drift(
    *,
    embedding_files: list[Path],
    output_dir: Path,
    crack_init_delta_cutoff: float = 0.02,
    normalization: str = "teacher-step",
    spread: str = "std",
    window_start: float = 20.0,
    window_end: float = 40.0,
    formats: list[str] | None = None,
    include_raw_diagnostic: bool = True,
    max_trajectory_length: int | None = None,
) -> dict[str, object]:
    return plot_latent_teacher_drift(
        embedding_files=embedding_files,
        output_dir=output_dir,
        crack_init_delta_cutoff=crack_init_delta_cutoff,
        normalization=normalization,
        spread=spread,
        window_start=window_start,
        window_end=window_end,
        formats=formats or ["pdf"],
        include_raw_diagnostic=include_raw_diagnostic,
        max_trajectory_length=max_trajectory_length,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_plot_latent_teacher_drift(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_dir=Path(args.output_dir),
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        normalization=args.normalization,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        include_raw_diagnostic=args.include_raw_diagnostic,
        max_trajectory_length=args.max_trajectory_length,
    )
    print("Latent teacher-drift plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_velocity import plot_latent_velocity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Plot latent step-to-step velocity")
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
            "vertical pre/post markers, e.g. damage_max or damage_mae."
        ),
    )
    parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column. Both flags are required for markers.",
    )
    parser.add_argument(
        "--align-to-crack-init",
        action="store_true",
        help="Recenter aggregate/spaghetti plots at the first delta_d_max crossing.",
    )
    parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help="First delta_d_max >= this value defines crack init for velocity alignment.",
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
            "Maximum trajectory window to keep. With --align-to-crack-init, "
            "this is interpreted as timesteps after crack initiation."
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
    return parser


def run_plot_latent_velocity(
    *,
    embedding_files: list[Path],
    output_path: Path | None = None,
    output_dir: Path | None = None,
    max_trajectories: int = 4,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
    crack_init_delta_cutoff: float = 0.02,
    align_to_crack_init: bool = False,
    spread: str = "std",
    window_start: float = 20.0,
    window_end: float = 40.0,
    formats: list[str] | None = None,
    embedding_kind: str = "autoregressive",
    max_trajectory_length: int | None = None,
) -> dict[str, object]:
    return plot_latent_velocity(
        embedding_files=embedding_files,
        output_path=output_path,
        output_dir=output_dir,
        max_trajectories=max_trajectories,
        initiation_column=initiation_column,
        initiation_threshold=initiation_threshold,
        crack_init_delta_cutoff=crack_init_delta_cutoff,
        align_to_crack_init=align_to_crack_init,
        spread=spread,
        window_start=window_start,
        window_end=window_end,
        formats=formats or ["pdf"],
        embedding_kind=embedding_kind,
        max_trajectory_length=max_trajectory_length,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_plot_latent_velocity(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_path=Path(args.output) if args.output is not None else None,
        output_dir=Path(args.output_dir) if args.output_dir is not None else None,
        max_trajectories=args.max_trajectories,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        align_to_crack_init=args.align_to_crack_init,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        embedding_kind=args.embedding_kind,
        max_trajectory_length=args.max_trajectory_length,
    )
    print("Latent velocity plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

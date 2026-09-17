from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_velocity import plot_latent_velocity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Plot latent step-to-step velocity")
    parser.add_argument("embedding_files", nargs="+")
    parser.add_argument("--output", required=True, help="Output image path, e.g. velocity.png")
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
    return parser


def run_plot_latent_velocity(
    *,
    embedding_files: list[Path],
    output_path: Path,
    max_trajectories: int = 4,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
) -> dict[str, object]:
    return plot_latent_velocity(
        embedding_files=embedding_files,
        output_path=output_path,
        max_trajectories=max_trajectories,
        initiation_column=initiation_column,
        initiation_threshold=initiation_threshold,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_plot_latent_velocity(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_path=Path(args.output),
        max_trajectories=args.max_trajectories,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
    )
    print("Latent velocity plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

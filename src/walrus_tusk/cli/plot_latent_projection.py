from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_projection import plot_latent_projection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Plot 2D projections of latent embedding files")
    parser.add_argument(
        "embedding_files",
        nargs="+",
        help="One or more .npz files produced by walrus-tusk extract-latents",
    )
    parser.add_argument("--output-dir", required=True, help="Directory where projection figures are written")
    parser.add_argument(
        "--physical-column",
        default=None,
        help=(
            "Numeric column used for physical-color plots, e.g. damage_mae, "
            "damage_rmse, damage_max, g_c_mean. Use `walrus-tusk inspect-latents "
            "<file.npz>` to list columns in a file. If omitted, a default available "
            "physical column is selected."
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
        "--no-umap",
        action="store_true",
        help="Only render PCA plots; by default UMAP is rendered when umap-learn is installed.",
    )
    parser.add_argument("--random-state", type=int, default=0, help="Random seed for UMAP when rendered")
    parser.add_argument(
        "--embedding-kind",
        choices=["all", "autoregressive", "teacher_forced"],
        default="autoregressive",
        help=(
            "Rows to plot in trajectory, timestep, and physical-color plots. "
            "Default autoregressive plots rollout-context rows. The separate "
            "embedding-kind plot still shows both row types when present."
        ),
    )
    parser.add_argument(
        "--projection-fit-kind",
        choices=["auto", "all", "autoregressive", "teacher_forced"],
        default="auto",
        help=(
            "Rows used to fit the PCA/UMAP coordinate system before transforming "
            "the plotted rows. auto fits teacher_forced rows when paired "
            "embeddings are present."
        ),
    )
    parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help=(
            "Cutoff for delta_d_max used to split latent points into "
            "pre-crack-init and post-crack-init plots. Defaults to 0.02."
        ),
    )
    parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum number of timesteps to keep from each trajectory before "
            "fitting and plotting projections. If omitted, full trajectories are used."
        ),
    )
    parser.add_argument(
        "--descr",
        default=None,
        help=(
            "Short description appended to manuscript-ready figure filenames, "
            "e.g. a run or dataset label."
        ),
    )
    parser.add_argument(
        "--highlight-trajectory",
        default=None,
        help=(
            "Validation trajectory to draw as a curve on the manuscript PCA/UMAP "
            "figures, e.g. 001. Matches trajectory_id exactly, or by its trailing "
            "number. Dashed before crack init, solid after."
        ),
    )
    return parser


def run_plot_latent_projection(
    *,
    embedding_files: list[Path],
    output_dir: Path,
    physical_column: str | None = None,
    formats: list[str] | None = None,
    include_umap: bool = True,
    random_state: int = 0,
    embedding_kind: str = "autoregressive",
    projection_fit_kind: str = "auto",
    crack_init_delta_cutoff: float = 0.02,
    max_trajectory_length: int | None = None,
    descr: str | None = None,
    highlight_trajectory: str | None = None,
) -> dict[str, object]:
    return plot_latent_projection(
        embedding_files=embedding_files,
        output_dir=output_dir,
        physical_column=physical_column,
        formats=formats or ["pdf"],
        include_umap=include_umap,
        random_state=random_state,
        embedding_kind=embedding_kind,
        projection_fit_kind=projection_fit_kind,
        crack_init_delta_cutoff=crack_init_delta_cutoff,
        max_trajectory_length=max_trajectory_length,
        descr=descr,
        highlight_trajectory=highlight_trajectory,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_plot_latent_projection(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_dir=Path(args.output_dir),
        physical_column=args.physical_column,
        formats=args.formats,
        include_umap=not args.no_umap,
        random_state=args.random_state,
        embedding_kind=args.embedding_kind,
        projection_fit_kind=args.projection_fit_kind,
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        max_trajectory_length=args.max_trajectory_length,
        descr=args.descr,
        highlight_trajectory=args.highlight_trajectory,
    )
    print("Latent projection plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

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
        help="Output format, e.g. png or pdf. Can be repeated. Defaults to png.",
    )
    parser.add_argument(
        "--no-umap",
        action="store_true",
        help="Only render PCA plots; by default UMAP is rendered when umap-learn is installed.",
    )
    parser.add_argument("--random-state", type=int, default=0, help="Random seed for UMAP when rendered")
    return parser


def run_plot_latent_projection(
    *,
    embedding_files: list[Path],
    output_dir: Path,
    physical_column: str | None = None,
    formats: list[str] | None = None,
    include_umap: bool = True,
    random_state: int = 0,
) -> dict[str, object]:
    return plot_latent_projection(
        embedding_files=embedding_files,
        output_dir=output_dir,
        physical_column=physical_column,
        formats=formats or ["png"],
        include_umap=include_umap,
        random_state=random_state,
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
    )
    print("Latent projection plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

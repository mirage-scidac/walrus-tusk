from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_columns import add_latent_column_from_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Add a custom per-timestep metric/loss column to a latent embeddings .npz file"
    )
    parser.add_argument("--input", required=True, help="Input .npz from extract-latents")
    parser.add_argument("--csv", required=True, help="CSV with trajectory_id, timestep, and value columns")
    parser.add_argument("--output", required=True, help="Output .npz path")
    parser.add_argument("--value-column", required=True, help="Numeric CSV column to merge, e.g. my_loss")
    parser.add_argument(
        "--output-column",
        default=None,
        help="Column name to write into the output .npz. Defaults to --value-column.",
    )
    parser.add_argument(
        "--trajectory-column",
        default="trajectory_id",
        help="CSV column matching latent trajectory_id values.",
    )
    parser.add_argument(
        "--timestep-column",
        default="timestep",
        help="CSV column matching latent timestep values.",
    )
    parser.add_argument(
        "--missing",
        choices=["nan", "error"],
        default="nan",
        help="How to handle latent rows missing from the CSV. Defaults to nan.",
    )
    return parser


def run_add_latent_column(
    *,
    input_path: Path,
    csv_path: Path,
    output_path: Path,
    value_column: str,
    output_column: str | None = None,
    trajectory_column: str = "trajectory_id",
    timestep_column: str = "timestep",
    missing: str = "nan",
) -> dict[str, object]:
    return add_latent_column_from_csv(
        input_path=input_path,
        csv_path=csv_path,
        output_path=output_path,
        value_column=value_column,
        output_column=output_column,
        trajectory_column=trajectory_column,
        timestep_column=timestep_column,
        missing=missing,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_add_latent_column(
        input_path=Path(args.input),
        csv_path=Path(args.csv),
        output_path=Path(args.output),
        value_column=args.value_column,
        output_column=args.output_column,
        trajectory_column=args.trajectory_column,
        timestep_column=args.timestep_column,
        missing=args.missing,
    )
    print("Latent column added")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

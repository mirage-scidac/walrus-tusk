from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from walrus_tusk.core.latent_probe import probe_latent_decodability


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("embedding_files", nargs="+")
    parser.add_argument("--output-csv", default=None, help="Optional CSV path for probe results")
    parser.add_argument(
        "--continuous-target",
        default=None,
        help=(
            "Required numeric target column for linear regression, e.g. "
            "<field>_mean or <field>_mae. Use `walrus-tusk inspect-latents "
            "<file.npz>` to list columns."
        ),
    )
    parser.add_argument(
        "--initiation-column",
        default=None,
        help=(
            "Numeric column used with --initiation-threshold to create a binary "
            "pre/post label, e.g. <field>_max."
        ),
    )
    parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column (>=). Both flags are required for binary metrics.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.25,
        help="Fraction of trajectories held out for testing.",
    )
    parser.add_argument("--random-state", type=int, default=0, help="Random seed for trajectory split")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Probe linear decodability of latent embeddings")
    add_arguments(parser)
    return parser


def run_probe_latent_decodability(
    *,
    embedding_files: list[Path],
    output_csv: Path | None = None,
    continuous_target: str | None = None,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
    test_fraction: float = 0.25,
    random_state: int = 0,
) -> dict[str, Any]:
    return probe_latent_decodability(
        embedding_files=embedding_files,
        output_csv=output_csv,
        continuous_target=continuous_target,
        initiation_column=initiation_column,
        initiation_threshold=initiation_threshold,
        test_fraction=test_fraction,
        random_state=random_state,
    )


def run_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return run_probe_latent_decodability(
        embedding_files=[Path(path).expanduser().resolve() for path in args.embedding_files],
        output_csv=(
            Path(args.output_csv).expanduser().resolve()
            if args.output_csv is not None
            else None
        ),
        continuous_target=args.continuous_target,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        test_fraction=args.test_fraction,
        random_state=args.random_state,
    )


def main() -> None:
    result = run_from_args(build_parser().parse_args())
    print("Latent decodability probe complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

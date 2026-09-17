from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_probe import probe_latent_decodability


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Probe linear decodability of latent embeddings")
    parser.add_argument("embedding_files", nargs="+")
    parser.add_argument("--output-csv", default=None, help="Optional CSV path for probe results")
    parser.add_argument(
        "--continuous-target",
        default=None,
        help=(
            "Numeric target column for linear regression, e.g. damage_mae, "
            "damage_max, g_c_mean. Use `walrus-tusk inspect-latents <file.npz>` "
            "to list columns. If omitted, a default available physical column is selected."
        ),
    )
    parser.add_argument(
        "--initiation-column",
        default=None,
        help=(
            "Numeric column used with --initiation-threshold to create a binary "
            "pre/post label, e.g. damage_max or damage_mae."
        ),
    )
    parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column. Both flags are required for binary metrics.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.25,
        help="Fraction of trajectories held out for testing.",
    )
    parser.add_argument("--random-state", type=int, default=0, help="Random seed for trajectory split")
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
) -> dict[str, object]:
    return probe_latent_decodability(
        embedding_files=embedding_files,
        output_csv=output_csv,
        continuous_target=continuous_target,
        initiation_column=initiation_column,
        initiation_threshold=initiation_threshold,
        test_fraction=test_fraction,
        random_state=random_state,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_probe_latent_decodability(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_csv=Path(args.output_csv) if args.output_csv is not None else None,
        continuous_target=args.continuous_target,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        test_fraction=args.test_fraction,
        random_state=args.random_state,
    )
    print("Latent decodability probe complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

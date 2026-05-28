from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.rollout_field_plots import render_rollout_field_comparison_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Plot rollout field comparisons as a PDF")
    parser.add_argument("--dump-dir", required=True, help="Directory containing ypred_*.npy and yref_*.npy dumps")
    parser.add_argument("--split", default="test", choices=["valid", "test"], help="Which dump split to plot")
    parser.add_argument("--epoch", type=int, default=None, help="Epoch number to plot; defaults to the latest available epoch")
    parser.add_argument("--max-samples", type=int, default=10, help="Maximum number of samples to include in the PDF")
    parser.add_argument("--channel-index", type=int, default=0, help="Channel index to plot from the final rollout frame")
    parser.add_argument("--output-pdf", default=None, help="Optional output PDF path")
    return parser


def run_plot_rollout_fields(
    *,
    dump_dir: Path,
    split: str = "test",
    epoch: int | None = None,
    max_samples: int = 10,
    channel_index: int = 0,
    output_pdf: Path | None = None,
) -> dict[str, str | int | None]:
    rendered_path = render_rollout_field_comparison_pdf(
        dump_dir=dump_dir,
        split=split,
        epoch=epoch,
        max_samples=max_samples,
        channel_index=channel_index,
        output_pdf=output_pdf,
    )
    return {
        "dump_dir": str(dump_dir.expanduser().resolve()),
        "split": split,
        "epoch": epoch,
        "max_samples": max_samples,
        "channel_index": channel_index,
        "output_pdf": str(rendered_path),
    }


def main() -> None:
    args = build_parser().parse_args()
    result = run_plot_rollout_fields(
        dump_dir=Path(args.dump_dir),
        split=args.split,
        epoch=args.epoch,
        max_samples=args.max_samples,
        channel_index=args.channel_index,
        output_pdf=Path(args.output_pdf) if args.output_pdf is not None else None,
    )
    print("Rollout field plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.predictor import export_model_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Export a portable walrus-tusk model bundle")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--no-copy-checkpoint",
        action="store_true",
        help="Reference the checkpoint in place instead of copying it into the bundle.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bundle = export_model_bundle(
        checkpoint_path=Path(args.checkpoint_path),
        manifest_path=Path(args.manifest_path),
        output_dir=Path(args.output_dir),
        copy_checkpoint=not args.no_copy_checkpoint,
    )
    print("Model bundle exported")
    print(f"bundle_dir: {bundle.root}")
    print(f"checkpoint_path: {bundle.checkpoint_path}")
    print(f"manifest_path: {bundle.manifest_path}")
    print(f"effective_config_path: {bundle.effective_config_path}")


if __name__ == "__main__":
    main()

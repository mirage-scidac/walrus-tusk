from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Download phase-field dataset snapshot")
    parser.add_argument("--target_dir", required=True, help="name of directory to download the snapshot into")

    return parser

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    target_root = Path(__file__).resolve().parent / f"{args.target_dir}"
    target_root.mkdir(parents=True, exist_ok=True)

    repo_id = "smartFRACs/material_fracturing"
    filename = "PHASE-FIELD/steel/horizontal_bc/test_z_batch_000.tar.gz"
    snapshot_root = target_root / "snapshot"
    snapshot_root.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        local_dir=target_root,
        local_dir_use_symlinks=False,
    )
    print(downloaded)


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files


def _choose_checkpoint_filename(repo_id: str, revision: str | None, repo_type: str) -> str:
    files = list_repo_files(repo_id=repo_id, revision=revision, repo_type=repo_type)
    candidates = [
        f
        for f in files
        if f.endswith((".pt", ".pth", ".ckpt", ".safetensors"))
    ]
    if not candidates:
        raise RuntimeError(
            f"No checkpoint-like files found in {repo_id}. "
            "Pass --filename explicitly."
        )
    if len(candidates) > 1:
        joined = "\n  - " + "\n  - ".join(candidates)
        raise RuntimeError(
            "Multiple checkpoint-like files found. Pass --filename explicitly."
            f" Candidates:{joined}"
        )
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser("Download a Walrus pretrained checkpoint from Hugging Face")
    parser.add_argument(
        "--repo-id",
        default="polymathic-ai/walrus",
        help="Hugging Face model repo id.",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Checkpoint file path in repo. If omitted, script auto-selects when unambiguous.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional branch/tag/commit revision.",
    )
    parser.add_argument(
        "--repo-type",
        default="model",
        choices=["model", "dataset", "space"],
        help="Hugging Face repo type.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        help="Destination directory under repo root.",
    )
    parser.add_argument(
        "--output-name",
        default="walrus.pt",
        help="Local filename for the downloaded checkpoint.",
    )
    args = parser.parse_args()

    filename = args.filename or _choose_checkpoint_filename(
        repo_id=args.repo_id,
        revision=args.revision,
        repo_type=args.repo_type,
    )

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    downloaded = hf_hub_download(
        repo_id=args.repo_id,
        filename=filename,
        revision=args.revision,
        repo_type=args.repo_type,
        local_dir=str(checkpoint_dir),
        local_dir_use_symlinks=False,
    )

    src = Path(downloaded)
    target = checkpoint_dir / args.output_name
    if src.resolve() != target.resolve():
        shutil.copy2(src, target)

    print(f"Downloaded from repo: {args.repo_id}")
    print(f"Remote file: {filename}")
    print(f"Checkpoint path: {target}")


if __name__ == "__main__":
    main()

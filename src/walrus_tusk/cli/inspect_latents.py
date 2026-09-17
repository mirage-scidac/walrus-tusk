from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.latent_projection import load_latent_embedding


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Inspect columns and metadata in a latent embeddings .npz file"
    )
    parser.add_argument("embedding_file")
    return parser


def inspect_latents(*, embedding_file: Path) -> dict[str, object]:
    table = load_latent_embedding(embedding_file)
    return {
        "path": str(table.path),
        "config_id": table.config_id,
        "rows": int(table.embedding.shape[0]),
        "embedding_dim": int(table.embedding.shape[1]),
        "plottable_columns": sorted(table.columns),
        "reserved_columns": [
            "trajectory_id",
            "trajectory_path",
            "sample_index",
            "timestep",
            "embedding",
            "metadata_json",
        ],
    }


def main() -> None:
    args = build_parser().parse_args()
    result = inspect_latents(embedding_file=Path(args.embedding_file))
    print("Latent embeddings file")
    print(f"path: {result['path']}")
    print(f"config_id: {result['config_id']}")
    print(f"rows: {result['rows']}")
    print(f"embedding_dim: {result['embedding_dim']}")
    print("plottable_columns:")
    for name in result["plottable_columns"]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()

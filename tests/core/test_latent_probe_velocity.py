from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from walrus_tusk.core.latent_probe import probe_latent_decodability
from walrus_tusk.core.latent_velocity import plot_latent_velocity


def _write_probe_embeddings(path: Path) -> None:
    trajectory_id = np.asarray(["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4)
    timestep = np.asarray([0, 1, 2, 3] * 4, dtype=np.int64)
    base = np.arange(16, dtype=np.float32)
    embedding = np.stack(
        [
            base,
            np.sin(base),
            np.cos(base),
        ],
        axis=1,
    ).astype(np.float32)
    damage_max = np.tile(np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32), 4)
    np.savez_compressed(
        path,
        embedding=embedding,
        trajectory_id=trajectory_id,
        timestep=timestep,
        damage_max=damage_max,
        metadata_json=np.asarray(json.dumps({"config_id": "probe_demo"})),
    )


def test_probe_latent_decodability_writes_csv(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    output_csv = tmp_path / "probe.csv"
    _write_probe_embeddings(embeddings)

    result = probe_latent_decodability(
        embedding_files=[embeddings],
        output_csv=output_csv,
        continuous_target="damage_max",
        initiation_column="damage_max",
        initiation_threshold=0.5,
        test_fraction=0.25,
        random_state=1,
    )

    assert output_csv.exists()
    assert result["results"][0]["config_id"] == "probe_demo"
    assert result["results"][0]["continuous_target"] == "damage_max"
    assert result["results"][0]["binary_target"] == "damage_max>=0.5"
    with output_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["config_id"] == "probe_demo"
    assert rows[0]["continuous_target"] == "damage_max"


def test_plot_latent_velocity_renders_png(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    output = tmp_path / "velocity.png"
    _write_probe_embeddings(embeddings)

    result = plot_latent_velocity(
        embedding_files=[embeddings],
        output_path=output,
        max_trajectories=2,
        initiation_column="damage_max",
        initiation_threshold=0.5,
    )

    assert Path(result["output_path"]).exists()
    assert output.read_bytes().startswith(b"\x89PNG")
    assert result["initiation_marker"] == "damage_max>=0.5"
    assert result["trajectories"]["probe_demo"] == ["a", "b"]

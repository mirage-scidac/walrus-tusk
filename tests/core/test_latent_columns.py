from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from walrus_tusk.core.latent_columns import add_latent_column_from_csv


def _write_latents(path: Path) -> None:
    np.savez_compressed(
        path,
        embedding=np.ones((3, 2), dtype=np.float32),
        trajectory_id=np.asarray(["a", "a", "b"]),
        timestep=np.asarray([1, 2, 1], dtype=np.int64),
        metadata_json=np.asarray(json.dumps({"config_id": "demo"})),
    )


def test_add_latent_column_from_csv_merges_by_trajectory_and_timestep(
    tmp_path: Path,
) -> None:
    latents = tmp_path / "latents.npz"
    csv_path = tmp_path / "loss.csv"
    output = tmp_path / "augmented.npz"
    _write_latents(latents)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["trajectory_id", "timestep", "custom_loss"])
        writer.writeheader()
        writer.writerow({"trajectory_id": "a", "timestep": 1, "custom_loss": 0.1})
        writer.writerow({"trajectory_id": "a", "timestep": 2, "custom_loss": 0.2})
        writer.writerow({"trajectory_id": "b", "timestep": 1, "custom_loss": 0.3})

    result = add_latent_column_from_csv(
        input_path=latents,
        csv_path=csv_path,
        output_path=output,
        value_column="custom_loss",
    )

    assert result["matched_rows"] == 3
    with np.load(output) as payload:
        np.testing.assert_allclose(payload["custom_loss"], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(payload["embedding"], np.ones((3, 2), dtype=np.float32))


def test_add_latent_column_from_csv_can_write_nan_for_missing_rows(
    tmp_path: Path,
) -> None:
    latents = tmp_path / "latents.npz"
    csv_path = tmp_path / "loss.csv"
    output = tmp_path / "augmented.npz"
    _write_latents(latents)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["trajectory_id", "timestep", "loss"])
        writer.writeheader()
        writer.writerow({"trajectory_id": "a", "timestep": 1, "loss": 0.1})

    result = add_latent_column_from_csv(
        input_path=latents,
        csv_path=csv_path,
        output_path=output,
        value_column="loss",
        output_column="my_loss",
    )

    assert result["missing_rows"] == 2
    with np.load(output) as payload:
        assert np.isnan(payload["my_loss"][1])
        assert np.isnan(payload["my_loss"][2])

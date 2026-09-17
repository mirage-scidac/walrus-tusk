from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


RESERVED_LATENT_COLUMNS = {
    "embedding",
    "trajectory_id",
    "trajectory_path",
    "sample_index",
    "timestep",
    "metadata_json",
}


def _load_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: np.asarray(payload[name]) for name in payload.files}


def add_latent_column_from_csv(
    *,
    input_path: str | Path,
    csv_path: str | Path,
    output_path: str | Path,
    value_column: str,
    output_column: str | None = None,
    trajectory_column: str = "trajectory_id",
    timestep_column: str = "timestep",
    missing: str = "nan",
) -> dict[str, Any]:
    """Merge a per-trajectory/timestep numeric column into a latent .npz file."""

    if missing not in {"nan", "error"}:
        raise ValueError("missing must be either 'nan' or 'error'")
    resolved_input = Path(input_path).expanduser().resolve()
    resolved_csv = Path(csv_path).expanduser().resolve()
    resolved_output = Path(output_path).expanduser().resolve()
    new_column = output_column or value_column
    if new_column in RESERVED_LATENT_COLUMNS:
        raise ValueError(f"Cannot overwrite reserved latent column {new_column!r}")

    arrays = _load_npz_arrays(resolved_input)
    if "trajectory_id" not in arrays or "timestep" not in arrays:
        raise ValueError("Latent file must contain trajectory_id and timestep arrays")
    row_count = int(arrays["trajectory_id"].shape[0])
    values_by_key: dict[tuple[str, int], float] = {}
    with resolved_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {resolved_csv}")
        missing_columns = [
            name
            for name in (trajectory_column, timestep_column, value_column)
            if name not in reader.fieldnames
        ]
        if missing_columns:
            raise KeyError(
                f"CSV is missing required columns {missing_columns}. "
                f"Available columns: {reader.fieldnames}"
            )
        for row in reader:
            key = (str(row[trajectory_column]), int(float(row[timestep_column])))
            values_by_key[key] = float(row[value_column])

    merged = np.full(row_count, np.nan, dtype=np.float32)
    missing_keys: list[tuple[str, int]] = []
    for index, (trajectory_id, timestep) in enumerate(
        zip(arrays["trajectory_id"], arrays["timestep"])
    ):
        key = (str(trajectory_id), int(timestep))
        if key in values_by_key:
            merged[index] = np.float32(values_by_key[key])
        else:
            missing_keys.append(key)
    if missing == "error" and missing_keys:
        preview = ", ".join(f"{trajectory}:{timestep}" for trajectory, timestep in missing_keys[:5])
        raise KeyError(
            f"CSV did not provide values for {len(missing_keys)} latent rows. "
            f"First missing keys: {preview}"
        )

    arrays[new_column] = merged
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(resolved_output, **arrays)
    return {
        "input_path": str(resolved_input),
        "csv_path": str(resolved_csv),
        "output_path": str(resolved_output),
        "output_column": new_column,
        "rows": row_count,
        "matched_rows": row_count - len(missing_keys),
        "missing_rows": len(missing_keys),
    }

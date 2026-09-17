from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.latent_projection import LatentEmbeddingTable, load_latent_embedding


def _trajectory_velocity(table: LatentEmbeddingTable, trajectory_id: str) -> tuple[np.ndarray, np.ndarray]:
    mask = table.trajectory_id == trajectory_id
    order = np.argsort(table.timestep[mask])
    indices = np.flatnonzero(mask)[order]
    embedding = table.embedding[indices]
    timestep = table.timestep[indices]
    if embedding.shape[0] < 2:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    velocity = np.linalg.norm(np.diff(embedding, axis=0), axis=1)
    return timestep[1:].astype(np.float32, copy=False), velocity.astype(np.float32, copy=False)


def _initiation_timestep(
    table: LatentEmbeddingTable,
    trajectory_id: str,
    *,
    initiation_column: str | None,
    initiation_threshold: float | None,
) -> float | None:
    if initiation_column is None or initiation_threshold is None:
        return None
    if initiation_column not in table.columns:
        raise KeyError(
            f"Initiation column {initiation_column!r} not found in {table.path}. "
            f"Available columns: {sorted(table.columns)}"
        )
    mask = table.trajectory_id == trajectory_id
    order = np.argsort(table.timestep[mask])
    indices = np.flatnonzero(mask)[order]
    values = np.asarray(table.columns[initiation_column], dtype=np.float32)[indices]
    crosses = np.flatnonzero(values >= initiation_threshold)
    if not crosses.size:
        return None
    return float(table.timestep[indices[crosses[0]]])


def plot_latent_velocity(
    *,
    embedding_files: Iterable[str | Path],
    output_path: str | Path,
    max_trajectories: int = 4,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
) -> dict[str, Any]:
    if max_trajectories < 1:
        raise ValueError("max_trajectories must be >= 1")
    if (initiation_column is None) != (initiation_threshold is None):
        raise ValueError(
            "Both initiation_column and initiation_threshold are required for initiation markers."
        )
    tables = [load_latent_embedding(path) for path in embedding_files]
    if not tables:
        raise ValueError("At least one embeddings file is required.")

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for latent velocity plots.") from exc

    row_count = len(tables)
    fig, axes = plt.subplots(
        nrows=row_count,
        ncols=1,
        figsize=(8.0, max(3.5, 3.0 * row_count)),
        squeeze=False,
        constrained_layout=True,
    )
    selected: dict[str, list[str]] = {}
    for row, table in enumerate(tables):
        axis = axes[row][0]
        trajectories = sorted(set(str(value) for value in table.trajectory_id))[:max_trajectories]
        selected[table.config_id] = trajectories
        for trajectory in trajectories:
            timestep, velocity = _trajectory_velocity(table, trajectory)
            if not len(velocity):
                continue
            axis.plot(timestep, velocity, marker="o", linewidth=1.4, markersize=3.5, label=trajectory)
            tau = _initiation_timestep(
                table,
                trajectory,
                initiation_column=initiation_column,
                initiation_threshold=initiation_threshold,
            )
            if tau is not None:
                axis.axvline(tau, linestyle="--", linewidth=1.0, alpha=0.45)
        axis.set_title(table.config_id)
        axis.set_xlabel("timestep")
        axis.set_ylabel("latent velocity")
        axis.grid(alpha=0.25, linewidth=0.6)
        axis.legend(fontsize=8, frameon=False)
    fig.suptitle("Latent step-to-step velocity")

    rendered = Path(output_path).expanduser().resolve()
    rendered.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(rendered)
    plt.close(fig)
    return {
        "output_path": str(rendered),
        "config_ids": [table.config_id for table in tables],
        "trajectories": selected,
        "initiation_marker": (
            f"{initiation_column}>={initiation_threshold:g}"
            if initiation_column is not None and initiation_threshold is not None
            else None
        ),
    }

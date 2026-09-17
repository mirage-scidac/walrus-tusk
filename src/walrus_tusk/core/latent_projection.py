from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DEFAULT_PHYSICAL_COLUMNS = (
    "H_mean",
    "H_max",
    "psi_plus_mean",
    "psi_plus_max",
    "g_c_mean",
    "gc_mean",
    "damage_max",
    "damage_mean",
)


@dataclass(frozen=True)
class LatentEmbeddingTable:
    path: Path
    config_id: str
    embedding: np.ndarray
    trajectory_id: np.ndarray
    timestep: np.ndarray
    embedding_kind: np.ndarray
    columns: dict[str, np.ndarray]
    metadata: dict[str, Any]


def _load_metadata(payload: Any) -> dict[str, Any]:
    if "metadata_json" not in payload.files:
        return {}
    raw = payload["metadata_json"]
    text = str(raw.item() if hasattr(raw, "item") else raw)
    loaded = json.loads(text)
    return loaded if isinstance(loaded, dict) else {}


def load_latent_embedding(path: str | Path) -> LatentEmbeddingTable:
    resolved = Path(path).expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as payload:
        if "embedding" not in payload.files:
            raise ValueError(f"Embedding file is missing 'embedding': {resolved}")
        embedding = np.asarray(payload["embedding"], dtype=np.float32)
        if embedding.ndim != 2:
            raise ValueError(
                f"Expected embedding matrix with shape N x D, got {embedding.shape}"
            )
        row_count = embedding.shape[0]
        trajectory_id = np.asarray(
            payload["trajectory_id"] if "trajectory_id" in payload.files else np.arange(row_count),
            dtype=str,
        )
        timestep = np.asarray(
            payload["timestep"] if "timestep" in payload.files else np.arange(row_count),
            dtype=np.float32,
        )
        embedding_kind = np.asarray(
            (
                payload["embedding_kind"]
                if "embedding_kind" in payload.files
                else np.full(row_count, "autoregressive")
            ),
            dtype=str,
        )
        metadata = _load_metadata(payload)
        config_id = str(metadata.get("config_id") or resolved.stem)
        reserved = {
            "embedding",
            "trajectory_id",
            "trajectory_path",
            "sample_index",
            "timestep",
            "embedding_kind",
            "metadata_json",
        }
        columns = {
            name: np.asarray(payload[name])
            for name in payload.files
            if name not in reserved and np.asarray(payload[name]).shape[:1] == (row_count,)
        }
    return LatentEmbeddingTable(
        path=resolved,
        config_id=config_id,
        embedding=embedding,
        trajectory_id=trajectory_id,
        timestep=timestep,
        embedding_kind=embedding_kind,
        columns=columns,
        metadata=metadata,
    )


def _pca_2d(embedding: np.ndarray) -> np.ndarray:
    if embedding.shape[0] < 1:
        raise ValueError("Cannot project an empty embedding matrix.")
    centered = embedding - np.nanmean(embedding, axis=0, keepdims=True)
    centered = np.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
    if embedding.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float32)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2].T
    projected = centered @ components
    if projected.shape[1] == 1:
        projected = np.concatenate(
            [projected, np.zeros((projected.shape[0], 1), dtype=projected.dtype)],
            axis=1,
        )
    return projected[:, :2].astype(np.float32, copy=False)


def _umap_2d(embedding: np.ndarray, *, random_state: int) -> np.ndarray | None:
    try:
        from umap import UMAP  # type: ignore
    except ModuleNotFoundError:
        return None
    if embedding.shape[0] < 3:
        return None
    clean = np.nan_to_num(embedding, nan=0.0, posinf=0.0, neginf=0.0)
    n_neighbors = min(15, max(2, clean.shape[0] - 1))
    reducer = UMAP(n_components=2, n_neighbors=n_neighbors, random_state=random_state)
    return np.asarray(reducer.fit_transform(clean), dtype=np.float32)


def _choose_physical_column(
    tables: Iterable[LatentEmbeddingTable],
    requested: str | None,
) -> str | None:
    available = set.intersection(
        *(set(table.columns) for table in tables),
    )
    if requested is not None:
        if requested not in available:
            raise KeyError(
                f"Physical column {requested!r} is not present in every embedding file. "
                f"Common columns: {sorted(available)}"
            )
        return requested
    for candidate in DEFAULT_PHYSICAL_COLUMNS:
        if candidate in available:
            return candidate
    return None


def _numeric_range(values_by_config: list[np.ndarray]) -> tuple[float, float]:
    finite = [
        np.asarray(values, dtype=np.float32)[np.isfinite(values)]
        for values in values_by_config
    ]
    finite = [values for values in finite if values.size]
    if not finite:
        return 0.0, 1.0
    vmin = min(float(values.min()) for values in finite)
    vmax = max(float(values.max()) for values in finite)
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6
    return vmin, vmax


def _plot_projection_grid(
    *,
    tables: list[LatentEmbeddingTable],
    projections: list[np.ndarray],
    color_mode: str,
    output_path: Path,
    projection_name: str,
    physical_column: str | None,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for latent projection plots. Install matplotlib."
        ) from exc

    if color_mode == "physical" and physical_column is None:
        raise ValueError("physical_column is required for physical color mode.")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(tables),
        figsize=(5.0 * len(tables), 4.5),
        squeeze=False,
        constrained_layout=True,
    )
    axes_row = axes[0]

    colorbar = None
    if color_mode == "timestep":
        color_values = [np.asarray(table.timestep, dtype=np.float32) for table in tables]
        vmin, vmax = _numeric_range(color_values)
    elif color_mode == "physical":
        assert physical_column is not None
        color_values = [
            np.asarray(table.columns[physical_column], dtype=np.float32)
            for table in tables
        ]
        vmin, vmax = _numeric_range(color_values)
    else:
        color_values = []
        vmin, vmax = 0.0, 1.0

    for axis, table, projection_index in zip(axes_row, tables, range(len(tables))):
        projection = projections[projection_index]
        if color_mode in {"trajectory", "embedding_kind"}:
            labels_source = (
                table.trajectory_id
                if color_mode == "trajectory"
                else table.embedding_kind
            )
            unique_ids = {value: idx for idx, value in enumerate(sorted(set(labels_source)))}
            colors = np.asarray([unique_ids[value] for value in labels_source])
            scatter = axis.scatter(
                projection[:, 0],
                projection[:, 1],
                c=colors,
                cmap="tab20",
                s=22,
                alpha=0.85,
                linewidths=0.0,
            )
            handles = []
            labels = []
            for value, color_index in unique_ids.items():
                handles.append(
                    axis.scatter([], [], c=[scatter.cmap(scatter.norm(color_index))], s=22)
                )
                labels.append(value)
            if len(handles) <= 12:
                axis.legend(handles, labels, fontsize=7, loc="best", frameon=False)
        else:
            values = (
                np.asarray(table.timestep, dtype=np.float32)
                if color_mode == "timestep"
                else np.asarray(table.columns[str(physical_column)], dtype=np.float32)
            )
            scatter = axis.scatter(
                projection[:, 0],
                projection[:, 1],
                c=values,
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                s=22,
                alpha=0.85,
                linewidths=0.0,
            )
            colorbar = scatter
        axis.set_title(table.config_id)
        axis.set_xlabel(f"{projection_name} 1")
        axis.set_ylabel(f"{projection_name} 2")
        axis.grid(alpha=0.2, linewidth=0.6)

    if colorbar is not None:
        label = "timestep" if color_mode == "timestep" else str(physical_column)
        fig.colorbar(colorbar, ax=axes_row.tolist(), shrink=0.85, label=label)
    fig.suptitle(f"{projection_name.upper()} latent projection colored by {color_mode}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_latent_projection(
    *,
    embedding_files: Iterable[str | Path],
    output_dir: str | Path,
    physical_column: str | None = None,
    formats: Iterable[str] = ("png",),
    include_umap: bool = True,
    random_state: int = 0,
) -> dict[str, Any]:
    tables = [load_latent_embedding(path) for path in embedding_files]
    if not tables:
        raise ValueError("At least one embeddings file is required.")
    output_root = Path(output_dir).expanduser().resolve()
    normalized_formats = tuple(sorted({str(fmt).lower().lstrip(".") for fmt in formats}))
    if not normalized_formats:
        raise ValueError("At least one output format is required.")
    selected_physical_column = _choose_physical_column(tables, physical_column)

    pca_projections = [_pca_2d(table.embedding) for table in tables]
    projection_sets: list[tuple[str, list[np.ndarray]]] = [("pca", pca_projections)]
    umap_status = "not_requested"
    if include_umap:
        umap_projections = [
            _umap_2d(table.embedding, random_state=random_state)
            for table in tables
        ]
        if all(projection is not None for projection in umap_projections):
            projection_sets.append(("umap", [projection for projection in umap_projections if projection is not None]))
            umap_status = "rendered"
        else:
            umap_status = "skipped_missing_dependency_or_too_few_points"

    color_modes = ["trajectory", "timestep"]
    if any(len(set(table.embedding_kind.tolist())) > 1 for table in tables):
        color_modes.append("embedding_kind")
    if selected_physical_column is not None:
        color_modes.append("physical")

    outputs: list[str] = []
    for projection_name, projections in projection_sets:
        for color_mode in color_modes:
            for fmt in normalized_formats:
                suffix = (
                    selected_physical_column
                    if color_mode == "physical"
                    else color_mode
                )
                path = output_root / f"latent_{projection_name}_{suffix}.{fmt}"
                rendered = _plot_projection_grid(
                    tables=tables,
                    projections=projections,
                    color_mode=color_mode,
                    output_path=path,
                    projection_name=projection_name,
                    physical_column=selected_physical_column,
                )
                outputs.append(str(rendered))

    return {
        "output_dir": str(output_root),
        "output_paths": outputs,
        "config_ids": [table.config_id for table in tables],
        "physical_column": selected_physical_column,
        "umap_status": umap_status,
    }

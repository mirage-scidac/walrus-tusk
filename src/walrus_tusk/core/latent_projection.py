from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.latent_events import (
    EVENT_STAGE_POST,
    EVENT_STAGE_PRE,
    EventSpec,
    event_stage_labels,
    tables_have_event_column,
)


PAIRED_LATENT_DISTANCE_COLUMN = "paired_latent_l2"
EMBEDDING_KIND_MARKERS = {
    "autoregressive": "o",
    "teacher_forced": "^",
}
EMBEDDING_KIND_COLORS = {
    "autoregressive": "tab:blue",
    "teacher_forced": "tab:orange",
}
EVENT_STAGE_MARKERS = {
    EVENT_STAGE_PRE: "o",
    EVENT_STAGE_POST: "^",
}
HIGHLIGHT_EVENT_MARKER = "*"
HIGHLIGHT_TIMESTEP_COLOR = "black"
HIGHLIGHT_KIND_COLORS = {
    "autoregressive": "#08306b",
    "teacher_forced": "#7f2704",
}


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


def require_distinct_config_ids(tables: Iterable[LatentEmbeddingTable]) -> None:
    """Refuse inputs that share a config_id.

    Plots group, colour, label and name outputs by config_id, so two files with the same id (e.g.
    extractions of different models that all defaulted to the checkpoint name ``step_270``) would be
    merged into one series or overwrite each other's panels without any error.
    """

    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for table in tables:
        if table.config_id in seen:
            duplicates.append(f"{table.config_id!r} ({seen[table.config_id]} and {table.path})")
        else:
            seen[table.config_id] = str(table.path)
    if duplicates:
        raise ValueError(
            "Latent files must have distinct config_ids; duplicated: " + "; ".join(duplicates)
            + ". Extract each model with its own --config-id."
        )


def _filter_embedding_kind(
    table: LatentEmbeddingTable,
    embedding_kind: str | None,
) -> LatentEmbeddingTable:
    mask = _mask_for_embedding_kind(table, embedding_kind)
    if np.all(mask):
        return table
    return LatentEmbeddingTable(
        path=table.path,
        config_id=table.config_id,
        embedding=table.embedding[mask],
        trajectory_id=table.trajectory_id[mask],
        timestep=table.timestep[mask],
        embedding_kind=table.embedding_kind[mask],
        columns={
            name: np.asarray(values)[mask]
            for name, values in table.columns.items()
        },
        metadata=table.metadata,
    )


def _filter_max_trajectory_length(
    table: LatentEmbeddingTable,
    max_trajectory_length: int | None,
) -> LatentEmbeddingTable:
    if max_trajectory_length is None:
        return table
    if max_trajectory_length < 1:
        raise ValueError("max_trajectory_length must be at least 1 when provided.")

    keep = np.zeros(table.embedding.shape[0], dtype=bool)
    groups = sorted(
        {
            (str(trajectory), str(kind))
            for trajectory, kind in zip(table.trajectory_id, table.embedding_kind)
        }
    )
    for trajectory, kind in groups:
        group_indices = np.flatnonzero(
            (table.trajectory_id == trajectory) & (table.embedding_kind == kind)
        )
        order = np.lexsort((group_indices, table.timestep[group_indices]))
        capped_indices = group_indices[order[:max_trajectory_length]]
        keep[capped_indices] = True

    if np.all(keep):
        return table
    return LatentEmbeddingTable(
        path=table.path,
        config_id=table.config_id,
        embedding=table.embedding[keep],
        trajectory_id=table.trajectory_id[keep],
        timestep=table.timestep[keep],
        embedding_kind=table.embedding_kind[keep],
        columns={
            name: np.asarray(values)[keep]
            for name, values in table.columns.items()
        },
        metadata=table.metadata,
    )


def _mask_for_embedding_kind(
    table: LatentEmbeddingTable,
    embedding_kind: str | None,
) -> np.ndarray:
    if embedding_kind is None or embedding_kind == "all":
        return np.ones(table.embedding.shape[0], dtype=bool)
    mask = table.embedding_kind == embedding_kind
    if not np.any(mask):
        available = sorted(set(table.embedding_kind.tolist()))
        raise ValueError(
            f"Embedding kind {embedding_kind!r} is not present in {table.path}. "
            f"Available kinds: {available}"
        )
    return mask


def _fit_mask_for_kind(
    table: LatentEmbeddingTable,
    projection_fit_kind: str,
) -> np.ndarray:
    if projection_fit_kind == "all":
        return np.ones(table.embedding.shape[0], dtype=bool)
    if projection_fit_kind == "auto":
        has_teacher = np.any(table.embedding_kind == "teacher_forced")
        has_autoregressive = np.any(table.embedding_kind == "autoregressive")
        if has_teacher and has_autoregressive:
            return table.embedding_kind == "teacher_forced"
        return np.ones(table.embedding.shape[0], dtype=bool)
    mask = table.embedding_kind == projection_fit_kind
    if not np.any(mask):
        available = sorted(set(table.embedding_kind.tolist()))
        raise ValueError(
            f"Projection fit kind {projection_fit_kind!r} is not present in "
            f"{table.path}. Available kinds: {available}"
        )
    return mask


def _resolved_projection_fit_kind(
    table: LatentEmbeddingTable,
    projection_fit_kind: str,
) -> str:
    if projection_fit_kind != "auto":
        return projection_fit_kind
    has_teacher = np.any(table.embedding_kind == "teacher_forced")
    has_autoregressive = np.any(table.embedding_kind == "autoregressive")
    return "teacher_forced" if has_teacher and has_autoregressive else "all"


def _pca_2d(
    embedding: np.ndarray,
    *,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray:
    if embedding.shape[0] < 1:
        raise ValueError("Cannot project an empty embedding matrix.")
    if fit_mask is None:
        fit_mask = np.ones(embedding.shape[0], dtype=bool)
    fit_embedding = embedding[fit_mask]
    if fit_embedding.shape[0] < 1:
        raise ValueError("Cannot fit PCA projection with no fit rows.")
    center = np.nanmean(fit_embedding, axis=0, keepdims=True)
    centered = embedding - center
    centered = np.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
    fit_centered = fit_embedding - center
    fit_centered = np.nan_to_num(fit_centered, nan=0.0, posinf=0.0, neginf=0.0)
    if fit_embedding.shape[0] == 1:
        return np.zeros((embedding.shape[0], 2), dtype=np.float32)
    _u, _s, vt = np.linalg.svd(fit_centered, full_matrices=False)
    components = vt[:2].T
    projected = centered @ components
    if projected.shape[1] == 1:
        projected = np.concatenate(
            [projected, np.zeros((projected.shape[0], 1), dtype=projected.dtype)],
            axis=1,
        )
    return projected[:, :2].astype(np.float32, copy=False)


def _umap_2d(
    embedding: np.ndarray,
    *,
    random_state: int,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    try:
        from umap import UMAP  # type: ignore
    except ModuleNotFoundError:
        return None
    if fit_mask is None:
        fit_mask = np.ones(embedding.shape[0], dtype=bool)
    fit_count = int(np.count_nonzero(fit_mask))
    if fit_count < 3:
        return None
    clean = np.nan_to_num(embedding, nan=0.0, posinf=0.0, neginf=0.0)
    fit_clean = clean[fit_mask]
    n_neighbors = min(15, max(2, fit_clean.shape[0] - 1))
    reducer = UMAP(n_components=2, n_neighbors=n_neighbors, random_state=random_state)
    if np.all(fit_mask):
        return np.asarray(reducer.fit_transform(clean), dtype=np.float32)
    reducer.fit(fit_clean)
    projected = np.empty((clean.shape[0], 2), dtype=np.float32)
    projected[fit_mask] = np.asarray(reducer.embedding_, dtype=np.float32)
    projected[~fit_mask] = np.asarray(reducer.transform(clean[~fit_mask]), dtype=np.float32)
    return projected


def _physical_columns_to_plot(
    tables: Iterable[LatentEmbeddingTable],
    requested: Iterable[str] | str | None,
) -> list[str]:
    """Columns for physical-color plots.

    An explicit request is used as given (order kept, duplicates dropped). With no
    request, only the domain-agnostic paired_latent_l2 column is plotted when present.
    """

    tables_list = list(tables)
    available = set.intersection(
        *(set(table.columns) for table in tables_list),
    )
    if isinstance(requested, str):
        requested = [requested]
    requested_list = list(dict.fromkeys(requested or []))
    if requested_list:
        missing = [name for name in requested_list if name not in available]
        if missing:
            raise KeyError(
                f"Physical columns {missing} are not present in every embedding file. "
                f"Common columns: {sorted(available)}"
            )
        return requested_list

    columns: list[str] = []
    if PAIRED_LATENT_DISTANCE_COLUMN in available:
        columns.append(PAIRED_LATENT_DISTANCE_COLUMN)
    return columns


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


def _embedding_kind_marker(kind: str) -> str:
    return EMBEDDING_KIND_MARKERS.get(str(kind), "s")


def _embedding_kind_color(kind: str) -> str:
    return EMBEDDING_KIND_COLORS.get(str(kind), "tab:gray")


def _embedding_kind_label(kind: str) -> str:
    return str(kind).replace("_", " ")


def _has_mixed_embedding_kinds(tables: list[LatentEmbeddingTable]) -> bool:
    return any(len(set(table.embedding_kind.tolist())) > 1 for table in tables)


def _embedding_kinds_present(tables: list[LatentEmbeddingTable]) -> list[str]:
    present = set()
    for table in tables:
        present.update(str(kind) for kind in table.embedding_kind.tolist())
    preferred = ["autoregressive", "teacher_forced"]
    ordered = [kind for kind in preferred if kind in present]
    ordered.extend(sorted(present.difference(preferred)))
    return ordered


def _plot_projection_grid(
    *,
    tables: list[LatentEmbeddingTable],
    projections: list[np.ndarray],
    color_mode: str,
    output_path: Path,
    projection_name: str,
    physical_column: str | None,
    event: EventSpec | None = None,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for latent projection plots. Install matplotlib."
        ) from exc

    if color_mode == "physical" and physical_column is None:
        raise ValueError("physical_column is required for physical color mode.")
    if color_mode == "event" and event is None:
        raise ValueError("An EventSpec is required for event color mode.")
    show_kind_legend = _has_mixed_embedding_kinds(tables) or color_mode == "embedding_kind"
    kind_legend_values = _embedding_kinds_present(tables)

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
        if color_mode in {"trajectory", "embedding_kind", "event"}:
            if color_mode == "trajectory":
                labels_source = table.trajectory_id
            elif color_mode == "embedding_kind":
                labels_source = table.embedding_kind
            else:
                assert event is not None
                stages = event_stage_labels(table, event)
                labels_source = np.asarray(
                    [event.stage_label(stage) for stage in stages], dtype=str
                )
            if color_mode == "embedding_kind":
                unique_values = kind_legend_values
            elif color_mode == "event":
                assert event is not None
                present_labels = set(labels_source)
                unique_values = [
                    value
                    for value in (event.resolved_pre_label, event.resolved_post_label)
                    if value in present_labels
                ]
            else:
                unique_values = sorted(set(labels_source))
            unique_ids = {value: idx for idx, value in enumerate(unique_values)}
            colors = np.asarray([unique_ids[value] for value in labels_source])
            norm = plt.Normalize(vmin=0, vmax=max(len(unique_ids) - 1, 1))
            scatter = None
            for kind in sorted(set(table.embedding_kind.tolist())):
                mask = table.embedding_kind == kind
                scatter = axis.scatter(
                    projection[mask, 0],
                    projection[mask, 1],
                    c=colors[mask],
                    cmap="tab20",
                    norm=norm,
                    marker=_embedding_kind_marker(kind),
                    s=24,
                    alpha=0.85,
                    linewidths=0.0,
                )
            assert scatter is not None
            handles = []
            labels = []
            for value, color_index in unique_ids.items():
                handles.append(
                    axis.scatter(
                        [],
                        [],
                        c=[scatter.cmap(scatter.norm(color_index))],
                        marker=(
                            _embedding_kind_marker(str(value))
                            if color_mode == "embedding_kind"
                            else "o"
                        ),
                        s=24,
                    )
                )
                labels.append(
                    _embedding_kind_label(str(value))
                    if color_mode == "embedding_kind"
                    else value
                )
            if len(handles) <= 12 and color_mode != "embedding_kind":
                color_legend = axis.legend(
                    handles,
                    labels,
                    fontsize=7,
                    loc="best",
                    frameon=False,
                )
                if show_kind_legend and color_mode != "embedding_kind":
                    axis.add_artist(color_legend)
        else:
            values = (
                np.asarray(table.timestep, dtype=np.float32)
                if color_mode == "timestep"
                else np.asarray(table.columns[str(physical_column)], dtype=np.float32)
            )
            scatter = None
            for kind in sorted(set(table.embedding_kind.tolist())):
                mask = table.embedding_kind == kind
                scatter = axis.scatter(
                    projection[mask, 0],
                    projection[mask, 1],
                    c=values[mask],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    marker=_embedding_kind_marker(kind),
                    s=24,
                    alpha=0.85,
                    linewidths=0.0,
                )
            assert scatter is not None
            colorbar = scatter
        axis.set_title(table.config_id)
        axis.set_xlabel(f"{projection_name} 1")
        axis.set_ylabel(f"{projection_name} 2")
        axis.grid(alpha=0.2, linewidth=0.6)

    if colorbar is not None:
        label = "timestep" if color_mode == "timestep" else str(physical_column)
        fig.colorbar(colorbar, ax=axes_row.tolist(), shrink=0.85, label=label)
    if show_kind_legend:
        kind_norm = plt.Normalize(vmin=0, vmax=max(len(kind_legend_values) - 1, 1))
        kind_cmap = plt.get_cmap("tab20")
        kind_handles = [
            plt.Line2D(
                [0],
                [0],
                marker=_embedding_kind_marker(kind),
                color="none",
                markerfacecolor=(
                    kind_cmap(kind_norm(index))
                    if color_mode == "embedding_kind"
                    else "0.25"
                ),
                markeredgecolor=(
                    kind_cmap(kind_norm(index))
                    if color_mode == "embedding_kind"
                    else "0.25"
                ),
                linestyle="None",
                markersize=6,
            )
            for index, kind in enumerate(kind_legend_values)
        ]
        kind_labels = [_embedding_kind_label(kind) for kind in kind_legend_values]
        fig.legend(
            kind_handles,
            kind_labels,
            title="Embedding kind",
            fontsize=8,
            title_fontsize=8,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=max(1, len(kind_handles)),
            frameon=False,
        )
    color_title = event.slug if color_mode == "event" and event is not None else color_mode
    fig.suptitle(f"{projection_name.upper()} latent projection colored by {color_title}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _event_stage_labels(
    table: LatentEmbeddingTable,
    *,
    event: EventSpec | None,
) -> tuple[np.ndarray, bool]:
    """Per-row pre/post stage labels, and whether the event column was present."""

    has_event = event is not None and event.column in table.columns
    return event_stage_labels(table, event if has_event else None), has_event


def _present_event_stages(labels: np.ndarray) -> list[str]:
    return [
        stage for stage in (EVENT_STAGE_PRE, EVENT_STAGE_POST)
        if np.any(labels == stage)
    ]


def _event_legend_handles(plt_module: Any, present_stages: list[str]) -> list[Any]:
    return [
        plt_module.Line2D(
            [0],
            [0],
            marker=EVENT_STAGE_MARKERS[stage],
            linestyle="None",
            markerfacecolor="0.35",
            markeredgecolor="0.35",
            markersize=10,
        )
        for stage in present_stages
    ]


def _event_legend_entries(
    plt_module: Any,
    present_stages: list[str],
    *,
    event: EventSpec,
    highlight: bool = False,
) -> tuple[list[Any], list[str]]:
    handles = _event_legend_handles(plt_module, present_stages)
    labels = [event.stage_label(stage) for stage in present_stages]
    if highlight:
        handles.append(
            plt_module.Line2D(
                [0],
                [0],
                marker=HIGHLIGHT_EVENT_MARKER,
                linestyle="None",
                markerfacecolor=HIGHLIGHT_TIMESTEP_COLOR,
                markeredgecolor="white",
                markersize=14,
            )
        )
        labels.append(event.label)
    return handles, labels


def _add_event_legend(
    fig: Any,
    plt_module: Any,
    present_stages: list[str],
    *,
    event: EventSpec,
    highlight: bool = False,
) -> None:
    if not present_stages:
        return
    handles, labels = _event_legend_entries(
        plt_module, present_stages, event=event, highlight=highlight
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=len(labels),
        fontsize=12,
        frameon=False,
    )


def resolve_highlight_trajectory(table: LatentEmbeddingTable, requested: str) -> str:
    """Match a requested trajectory (e.g. "001") to a trajectory_id in table.

    An exact trajectory_id match wins. Otherwise a requested number matches the
    trailing number of a trajectory_id, so "001" or "1" matches "traj_001".
    """
    trajectory_ids = sorted(set(str(value) for value in table.trajectory_id))
    if requested in trajectory_ids:
        return requested
    candidates: list[str] = []
    if requested.isdigit():
        for trajectory_id in trajectory_ids:
            match = re.search(r"(\d+)$", trajectory_id)
            if match and int(match.group(1)) == int(requested):
                candidates.append(trajectory_id)
    if len(candidates) == 1:
        return candidates[0]
    preview = ", ".join(trajectory_ids[:10])
    if len(trajectory_ids) > 10:
        preview += ", ..."
    if candidates:
        raise ValueError(
            f"Trajectory {requested!r} is ambiguous in {table.path}: "
            f"{candidates}. Pass the full trajectory_id."
        )
    raise ValueError(
        f"Trajectory {requested!r} not found in {table.path}. "
        f"Available trajectory_id values: {preview}"
    )


def _draw_highlight_curve(
    axis: Any,
    *,
    table: LatentEmbeddingTable,
    projection: np.ndarray,
    stage_labels: np.ndarray,
    trajectory_id: str,
    embedding_kind: str,
    color: str,
) -> None:
    """Draw one trajectory as a curve with a star at its first post-event point."""
    from matplotlib import patheffects  # type: ignore

    indices = np.flatnonzero(
        (table.trajectory_id == trajectory_id) & (table.embedding_kind == embedding_kind)
    )
    if indices.size == 0:
        return
    indices = indices[np.argsort(table.timestep[indices], kind="stable")]
    points = projection[indices]
    axis.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        linewidth=2.2,
        zorder=5,
        path_effects=[patheffects.withStroke(linewidth=4.5, foreground="white")],
    )
    is_post = stage_labels[indices] == EVENT_STAGE_POST
    if np.any(is_post):
        event_point = points[int(np.argmax(is_post))]
        axis.plot(
            event_point[0],
            event_point[1],
            marker=HIGHLIGHT_EVENT_MARKER,
            linestyle="None",
            markersize=18,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1.2,
            zorder=6,
        )


def _plot_manuscript_figure(
    *,
    table: LatentEmbeddingTable,
    projection: np.ndarray,
    embedding_kind: str,
    projection_name: str,
    event: EventSpec | None,
    output_path: Path,
    highlight_trajectory_id: str | None = None,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for latent projection plots. Install matplotlib."
        ) from exc

    mask = table.embedding_kind == embedding_kind
    if not np.any(mask):
        return None

    points = projection[mask]
    timestep = np.asarray(table.timestep, dtype=np.float32)[mask]
    full_stage_labels, has_event = _event_stage_labels(table, event=event)
    stage_labels = full_stage_labels[mask]
    present_stages = _present_event_stages(stage_labels)

    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    scatter = None
    for stage in present_stages:
        stage_mask = stage_labels == stage
        scatter = axis.scatter(
            points[stage_mask, 0],
            points[stage_mask, 1],
            c=timestep[stage_mask],
            cmap="viridis",
            marker=EVENT_STAGE_MARKERS[stage],
            s=40,
            alpha=0.85,
            linewidths=0.0,
            rasterized=True,
        )
    if highlight_trajectory_id is not None:
        _draw_highlight_curve(
            axis,
            table=table,
            projection=projection,
            stage_labels=full_stage_labels,
            trajectory_id=highlight_trajectory_id,
            embedding_kind=embedding_kind,
            color=HIGHLIGHT_TIMESTEP_COLOR,
        )

    axis.set_xlabel(f"{projection_name.upper()} 1", fontsize=14)
    axis.set_ylabel(f"{projection_name.upper()} 2", fontsize=14)
    axis.tick_params(axis="both", labelsize=12)
    axis.grid(alpha=0.2, linewidth=0.6)

    if scatter is not None:
        colorbar = fig.colorbar(scatter, ax=axis)
        colorbar.set_label("timestep", fontsize=13)
        colorbar.ax.tick_params(labelsize=11)

    if has_event:
        assert event is not None
        _add_event_legend(
            fig,
            plt,
            present_stages,
            event=event,
            highlight=highlight_trajectory_id is not None,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return output_path


def _plot_manuscript_embedding_kind_figure(
    *,
    table: LatentEmbeddingTable,
    projection: np.ndarray,
    projection_name: str,
    event: EventSpec | None,
    output_path: Path,
    highlight_trajectory_id: str | None = None,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for latent projection plots. Install matplotlib."
        ) from exc

    kinds_present = _embedding_kinds_present([table])
    if len(kinds_present) < 2:
        return None

    full_stage_labels, has_event = _event_stage_labels(table, event=event)
    present_stages = _present_event_stages(full_stage_labels)
    stages = present_stages or [EVENT_STAGE_PRE]

    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    for kind in kinds_present:
        kind_mask = table.embedding_kind == kind
        for stage in stages:
            stage_mask = kind_mask & (full_stage_labels == stage)
            if not np.any(stage_mask):
                continue
            axis.scatter(
                projection[stage_mask, 0],
                projection[stage_mask, 1],
                color=_embedding_kind_color(kind),
                marker=EVENT_STAGE_MARKERS[stage],
                s=40,
                alpha=0.85,
                linewidths=0.0,
                rasterized=True,
            )
    if highlight_trajectory_id is not None:
        for kind in kinds_present:
            _draw_highlight_curve(
                axis,
                table=table,
                projection=projection,
                stage_labels=full_stage_labels,
                trajectory_id=highlight_trajectory_id,
                embedding_kind=kind,
                color=HIGHLIGHT_KIND_COLORS.get(kind, HIGHLIGHT_TIMESTEP_COLOR),
            )

    axis.set_xlabel(f"{projection_name.upper()} 1", fontsize=14)
    axis.set_ylabel(f"{projection_name.upper()} 2", fontsize=14)
    axis.tick_params(axis="both", labelsize=12)
    axis.grid(alpha=0.2, linewidth=0.6)

    kind_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=_embedding_kind_color(kind),
            markeredgecolor=_embedding_kind_color(kind),
            markersize=9,
        )
        for kind in kinds_present
    ]
    axis.legend(
        kind_handles,
        [_embedding_kind_label(kind) for kind in kinds_present],
        loc="best",
        fontsize=11,
        frameon=False,
    )

    if has_event:
        assert event is not None
        _add_event_legend(
            fig,
            plt,
            present_stages,
            event=event,
            highlight=highlight_trajectory_id is not None,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return output_path


MANUSCRIPT_GRID_ROW_LABELS = (
    "Autoregressive",
    "Teacher-forced",
    "Overlay",
)


def _plot_manuscript_grid_figure(
    *,
    tables: list[LatentEmbeddingTable],
    projections: list[np.ndarray],
    projection_name: str,
    event: EventSpec | None,
    output_path: Path,
    highlight_trajectory_ids: list[str] | None = None,
) -> Path | None:
    """Rows: autoregressive, teacher-forced, overlay. Columns: one per table.

    highlight_trajectory_ids, when given, holds one resolved trajectory_id per
    table to draw as a curve on top of the scatter points.
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for latent projection plots. Install matplotlib."
        ) from exc

    row_kinds = ("autoregressive", "teacher_forced")
    if not all(
        np.any(table.embedding_kind == kind) for table in tables for kind in row_kinds
    ):
        return None

    stage_labels = []
    has_event = False
    for table in tables:
        labels, table_has_event = _event_stage_labels(table, event=event)
        stage_labels.append(labels)
        has_event = has_event or table_has_event
    present_stages = _present_event_stages(np.concatenate(stage_labels))
    stages = present_stages or [EVENT_STAGE_PRE]

    timestep_mask = [
        np.isin(table.embedding_kind, row_kinds) for table in tables
    ]
    vmin, vmax = _numeric_range(
        [
            np.asarray(table.timestep, dtype=np.float32)[mask]
            for table, mask in zip(tables, timestep_mask)
        ]
    )

    ncols = len(tables)
    fig, axes = plt.subplots(
        nrows=3,
        ncols=ncols,
        figsize=(4.2 * ncols + 1.4, 12.0),
        sharex="col",
        # Each column (model) has its own PCA basis, so axes are shared within a column only.
        sharey="col",
        squeeze=False,
        constrained_layout=True,
    )

    scatter = None
    for col, (table, projection, labels) in enumerate(
        zip(tables, projections, stage_labels)
    ):
        timestep = np.asarray(table.timestep, dtype=np.float32)
        for row, kind in enumerate(row_kinds):
            axis = axes[row, col]
            kind_mask = table.embedding_kind == kind
            for stage in stages:
                stage_mask = kind_mask & (labels == stage)
                if not np.any(stage_mask):
                    continue
                scatter = axis.scatter(
                    projection[stage_mask, 0],
                    projection[stage_mask, 1],
                    c=timestep[stage_mask],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    marker=EVENT_STAGE_MARKERS[stage],
                    s=40,
                    alpha=0.85,
                    linewidths=0.0,
                    rasterized=True,
                )
            if highlight_trajectory_ids is not None:
                _draw_highlight_curve(
                    axis,
                    table=table,
                    projection=projection,
                    stage_labels=labels,
                    trajectory_id=highlight_trajectory_ids[col],
                    embedding_kind=kind,
                    color=HIGHLIGHT_TIMESTEP_COLOR,
                )

        overlay_axis = axes[2, col]
        for kind in row_kinds:
            kind_mask = table.embedding_kind == kind
            for stage in stages:
                stage_mask = kind_mask & (labels == stage)
                if not np.any(stage_mask):
                    continue
                overlay_axis.scatter(
                    projection[stage_mask, 0],
                    projection[stage_mask, 1],
                    color=_embedding_kind_color(kind),
                    marker=EVENT_STAGE_MARKERS[stage],
                    s=40,
                    alpha=0.85,
                    linewidths=0.0,
                    rasterized=True,
                )
        if highlight_trajectory_ids is not None:
            for kind in row_kinds:
                _draw_highlight_curve(
                    overlay_axis,
                    table=table,
                    projection=projection,
                    stage_labels=labels,
                    trajectory_id=highlight_trajectory_ids[col],
                    embedding_kind=kind,
                    color=HIGHLIGHT_KIND_COLORS[kind],
                )
        kind_handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=_embedding_kind_color(kind),
                markeredgecolor=_embedding_kind_color(kind),
                markersize=12,
            )
            for kind in row_kinds
        ]
        overlay_axis.legend(
            kind_handles,
            [_embedding_kind_label(kind) for kind in row_kinds],
            loc="best",
            fontsize=15,
            frameon=False,
        )

    for row in range(3):
        for col in range(ncols):
            axis = axes[row, col]
            axis.tick_params(axis="both", labelsize=15)
            axis.grid(alpha=0.2, linewidth=0.6)
            if row == 2:
                axis.set_xlabel(f"{projection_name.upper()} 1", fontsize=18)
            if col == 0:
                axis.set_ylabel(
                    f"{MANUSCRIPT_GRID_ROW_LABELS[row]}\n{projection_name.upper()} 2",
                    fontsize=18,
                )
            axis.label_outer()

    if scatter is not None:
        colorbar = fig.colorbar(scatter, ax=axes[:2, :].ravel().tolist(), shrink=0.9)
        colorbar.set_label("timestep", fontsize=18)
        colorbar.ax.tick_params(labelsize=15)

    if has_event and present_stages:
        assert event is not None
        handles, legend_labels = _event_legend_entries(
            plt,
            present_stages,
            event=event,
            highlight=highlight_trajectory_ids is not None,
        )
        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.065),
            ncol=len(legend_labels),
            fontsize=17,
            markerscale=1.3,
            frameon=False,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return output_path


def plot_latent_projection(
    *,
    embedding_files: Iterable[str | Path],
    output_dir: str | Path,
    physical_columns: Iterable[str] | str | None = None,
    formats: Iterable[str] = ("pdf",),
    include_umap: bool = True,
    random_state: int = 0,
    embedding_kind: str | None = "autoregressive",
    projection_fit_kind: str = "auto",
    event: EventSpec | None = None,
    max_trajectory_length: int | None = None,
    descr: str | None = None,
    highlight_trajectory: str | None = None,
) -> dict[str, Any]:
    """Render PCA/UMAP projections of latent embedding files.

    physical_columns: numeric columns for physical-color plots. When omitted, only
        paired_latent_l2 is plotted (if present).
    event: optional threshold event. When given and its column is present in every
        file, an event-stage plot ``latent_<proj>_<slug>`` is rendered and the
        manuscript figures mark pre/post stages and the event point.
    """
    all_tables = [
        _filter_max_trajectory_length(load_latent_embedding(path), max_trajectory_length)
        for path in embedding_files
    ]
    if not all_tables:
        raise ValueError("At least one embeddings file is required.")
    require_distinct_config_ids(all_tables)
    if event is not None and not tables_have_event_column(all_tables, event):
        missing = [str(table.path) for table in all_tables if event.column not in table.columns]
        raise ValueError(
            f"Event column {event.column!r} (from the event spec) is missing in: {', '.join(missing)}. "
            "Without it every point would be marked pre-event. Extract with the custom metric that "
            "writes it, or drop the event spec."
        )
    highlight_ids = (
        None
        if highlight_trajectory is None
        else [
            resolve_highlight_trajectory(table, str(highlight_trajectory))
            for table in all_tables
        ]
    )
    plotted_tables = [
        _filter_embedding_kind(table, embedding_kind)
        for table in all_tables
    ]
    plotted_masks = [
        _mask_for_embedding_kind(table, embedding_kind)
        for table in all_tables
    ]
    output_root = Path(output_dir).expanduser().resolve()
    normalized_formats = tuple(sorted({str(fmt).lower().lstrip(".") for fmt in formats}))
    if not normalized_formats:
        raise ValueError("At least one output format is required.")
    resolved_physical_columns = _physical_columns_to_plot(plotted_tables, physical_columns)
    fit_masks = [
        _fit_mask_for_kind(table, projection_fit_kind)
        for table in all_tables
    ]
    resolved_fit_kinds = [
        _resolved_projection_fit_kind(table, projection_fit_kind)
        for table in all_tables
    ]

    pca_projections = [
        _pca_2d(table.embedding, fit_mask=fit_mask)
        for table, fit_mask in zip(all_tables, fit_masks)
    ]
    projection_sets: list[tuple[str, list[np.ndarray]]] = [("pca", pca_projections)]
    umap_status = "not_requested"
    if include_umap:
        umap_projections = [
            _umap_2d(
                table.embedding,
                random_state=random_state,
                fit_mask=fit_mask,
            )
            for table, fit_mask in zip(all_tables, fit_masks)
        ]
        if all(projection is not None for projection in umap_projections):
            projection_sets.append(("umap", [projection for projection in umap_projections if projection is not None]))
            umap_status = "rendered"
        else:
            umap_status = "skipped_missing_dependency_or_too_few_points"

    color_modes = ["trajectory", "timestep"]
    render_embedding_kind_plot = any(
        len(set(table.embedding_kind.tolist())) > 1
        for table in all_tables
    )
    render_event_plot = tables_have_event_column(plotted_tables, event)

    outputs: list[str] = []
    for projection_name, projections in projection_sets:
        for color_mode in color_modes:
            for fmt in normalized_formats:
                path = output_root / f"latent_{projection_name}_{color_mode}.{fmt}"
                rendered = _plot_projection_grid(
                    tables=plotted_tables,
                    projections=[
                        projection[mask]
                        for projection, mask in zip(projections, plotted_masks)
                    ],
                    color_mode=color_mode,
                    output_path=path,
                    projection_name=projection_name,
                    physical_column=None,
                    event=event,
                )
                outputs.append(str(rendered))
        if render_embedding_kind_plot:
            for fmt in normalized_formats:
                path = output_root / f"latent_{projection_name}_embedding_kind.{fmt}"
                rendered = _plot_projection_grid(
                    tables=all_tables,
                    projections=projections,
                    color_mode="embedding_kind",
                    output_path=path,
                    projection_name=projection_name,
                    physical_column=None,
                    event=event,
                )
                outputs.append(str(rendered))
        if render_event_plot:
            assert event is not None
            for fmt in normalized_formats:
                path = output_root / f"latent_{projection_name}_{event.slug}.{fmt}"
                rendered = _plot_projection_grid(
                    tables=plotted_tables,
                    projections=[
                        projection[mask]
                        for projection, mask in zip(projections, plotted_masks)
                    ],
                    color_mode="event",
                    output_path=path,
                    projection_name=projection_name,
                    physical_column=None,
                    event=event,
                )
                outputs.append(str(rendered))
        for physical_column_name in resolved_physical_columns:
            for fmt in normalized_formats:
                path = output_root / f"latent_{projection_name}_{physical_column_name}.{fmt}"
                rendered = _plot_projection_grid(
                    tables=plotted_tables,
                    projections=[
                        projection[mask]
                        for projection, mask in zip(projections, plotted_masks)
                    ],
                    color_mode="physical",
                    output_path=path,
                    projection_name=projection_name,
                    physical_column=physical_column_name,
                    event=event,
                )
                outputs.append(str(rendered))

        descr_suffix = f"_{descr}" if descr else ""
        if highlight_trajectory is not None:
            descr_suffix += f"_traj{highlight_trajectory}"
        for table_index, (table, projection) in enumerate(zip(all_tables, projections)):
            table_highlight = None if highlight_ids is None else highlight_ids[table_index]
            for kind in _embedding_kinds_present([table]):
                for fmt in normalized_formats:
                    path = (
                        output_root
                        / f"latent_{projection_name}_manuscript_{kind}_{table.config_id}{descr_suffix}.{fmt}"
                    )
                    rendered = _plot_manuscript_figure(
                        table=table,
                        projection=projection,
                        embedding_kind=kind,
                        projection_name=projection_name,
                        event=event,
                        output_path=path,
                        highlight_trajectory_id=table_highlight,
                    )
                    if rendered is not None:
                        outputs.append(str(rendered))

            for fmt in normalized_formats:
                path = (
                    output_root
                    / f"latent_{projection_name}_manuscript_embedding_kind_{table.config_id}{descr_suffix}.{fmt}"
                )
                rendered = _plot_manuscript_embedding_kind_figure(
                    table=table,
                    projection=projection,
                    projection_name=projection_name,
                    event=event,
                    output_path=path,
                    highlight_trajectory_id=table_highlight,
                )
                if rendered is not None:
                    outputs.append(str(rendered))

        if len(all_tables) > 1:
            for fmt in normalized_formats:
                path = (
                    output_root
                    / f"latent_{projection_name}_manuscript_grid{descr_suffix}.{fmt}"
                )
                rendered = _plot_manuscript_grid_figure(
                    tables=all_tables,
                    projections=projections,
                    projection_name=projection_name,
                    event=event,
                    output_path=path,
                    highlight_trajectory_ids=highlight_ids,
                )
                if rendered is not None:
                    outputs.append(str(rendered))

    return {
        "output_dir": str(output_root),
        "output_paths": outputs,
        "config_ids": [table.config_id for table in all_tables],
        "physical_column": resolved_physical_columns[0] if resolved_physical_columns else None,
        "physical_columns": resolved_physical_columns,
        "umap_status": umap_status,
        "embedding_kind": embedding_kind or "all",
        "projection_fit_kind": projection_fit_kind,
        "resolved_projection_fit_kinds": resolved_fit_kinds,
        "event": event.to_dict() if event is not None else None,
        # a requested event with a missing column raises above
        "event_status": "rendered" if render_event_plot else "not_requested",
        "max_trajectory_length": max_trajectory_length,
        "descr": descr,
        "highlight_trajectory_ids": highlight_ids,
    }

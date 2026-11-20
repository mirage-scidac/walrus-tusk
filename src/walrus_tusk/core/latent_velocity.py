from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.latent_events import EventSpec, event_timestep
from walrus_tusk.core.latent_projection import (
    LatentEmbeddingTable,
    load_latent_embedding,
)


AUTOREGRESSIVE_KIND = "autoregressive"


@dataclass(frozen=True)
class _VelocitySeries:
    config_id: str
    trajectory_id: str
    timestep: np.ndarray
    velocity: np.ndarray
    relative_timestep: np.ndarray | None


def _trajectory_indices(
    table: LatentEmbeddingTable,
    trajectory_id: str,
    *,
    embedding_kind: str,
) -> np.ndarray:
    trajectory_mask = table.trajectory_id == trajectory_id
    if embedding_kind == "all":
        mask = trajectory_mask
    else:
        mask = trajectory_mask & (table.embedding_kind == embedding_kind)
    indices = np.flatnonzero(mask)
    order = np.argsort(table.timestep[indices])
    return indices[order]


def _trajectory_velocity(
    table: LatentEmbeddingTable,
    trajectory_id: str,
    *,
    embedding_kind: str = AUTOREGRESSIVE_KIND,
) -> tuple[np.ndarray, np.ndarray]:
    indices = _trajectory_indices(
        table,
        trajectory_id,
        embedding_kind=embedding_kind,
    )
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
    embedding_kind: str = AUTOREGRESSIVE_KIND,
) -> float | None:
    if initiation_column is None or initiation_threshold is None:
        return None
    if initiation_column not in table.columns:
        raise KeyError(
            f"Initiation column {initiation_column!r} not found in {table.path}. "
            f"Available columns: {sorted(table.columns)}"
        )
    indices = _trajectory_indices(
        table,
        trajectory_id,
        embedding_kind=embedding_kind,
    )
    values = np.asarray(table.columns[initiation_column], dtype=np.float32)[indices]
    crosses = np.flatnonzero(np.isfinite(values) & (values >= initiation_threshold))
    if not crosses.size:
        return None
    return float(table.timestep[indices[crosses[0]]])


def _collect_velocity_series(
    tables: list[LatentEmbeddingTable],
    *,
    event: EventSpec | None,
    embedding_kind: str,
    max_trajectory_length: int | None = None,
) -> tuple[list[_VelocitySeries], dict[str, list[str]]]:
    """Per-trajectory velocity series, aligned to the event when one is given."""
    if max_trajectory_length is not None and max_trajectory_length < 1:
        raise ValueError("max_trajectory_length must be at least 1 when provided.")
    series: list[_VelocitySeries] = []
    skipped: dict[str, list[str]] = {}
    for table in tables:
        skipped[table.config_id] = []
        for trajectory_id in sorted(set(str(value) for value in table.trajectory_id)):
            timestep, velocity = _trajectory_velocity(
                table,
                trajectory_id,
                embedding_kind=embedding_kind,
            )
            if timestep.size == 0:
                skipped[table.config_id].append(trajectory_id)
                continue
            relative_timestep = None
            if event is not None:
                tau = event_timestep(
                    table,
                    trajectory_id,
                    event,
                    embedding_kind=embedding_kind,
                )
                if tau is None:
                    skipped[table.config_id].append(trajectory_id)
                    continue
                relative_timestep = timestep - tau
            if max_trajectory_length is not None:
                x = relative_timestep if relative_timestep is not None else timestep
                mask = (
                    (x >= 0)
                    & (x <= max_trajectory_length)
                    & np.isfinite(x)
                    & np.isfinite(velocity)
                )
                timestep = timestep[mask]
                velocity = velocity[mask]
                if relative_timestep is not None:
                    relative_timestep = relative_timestep[mask]
                if timestep.size == 0:
                    skipped[table.config_id].append(trajectory_id)
                    continue
            series.append(
                _VelocitySeries(
                    config_id=table.config_id,
                    trajectory_id=trajectory_id,
                    timestep=timestep,
                    velocity=velocity,
                    relative_timestep=relative_timestep,
                )
            )
    if not series:
        raise ValueError("No latent velocity series could be plotted.")
    return series, skipped


def _aggregate_series(
    series: list[_VelocitySeries],
    *,
    use_relative_time: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    by_config: dict[str, list[_VelocitySeries]] = {}
    for item in series:
        by_config.setdefault(item.config_id, []).append(item)
    aggregates: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for config_id, items in by_config.items():
        times = sorted(
            set(
                float(value)
                for item in items
                for value in (
                    item.relative_timestep if use_relative_time else item.timestep
                )
            )
        )
        mean: list[float] = []
        spread: list[float] = []
        minimum: list[float] = []
        maximum: list[float] = []
        for time in times:
            values = np.concatenate(
                [
                    item.velocity[
                        (item.relative_timestep if use_relative_time else item.timestep)
                        == time
                    ]
                    for item in items
                    if np.any(
                        (item.relative_timestep if use_relative_time else item.timestep)
                        == time
                    )
                ]
            )
            mean.append(float(np.mean(values)))
            spread.append(float(np.std(values)))
            minimum.append(float(np.min(values)))
            maximum.append(float(np.max(values)))
        aggregates[config_id] = (
            np.asarray(times, dtype=np.float32),
            np.asarray(mean, dtype=np.float32),
            np.asarray(spread, dtype=np.float32),
            np.asarray(minimum, dtype=np.float32),
            np.asarray(maximum, dtype=np.float32),
        )
    return aggregates


def _plot_velocity_grid(
    *,
    tables: list[LatentEmbeddingTable],
    output_path: Path,
    max_trajectories: int,
    initiation_column: str | None,
    initiation_threshold: float | None,
    embedding_kind: str,
    max_trajectory_length: int | None = None,
) -> tuple[Path, dict[str, list[str]]]:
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
        trajectories = sorted(set(str(value) for value in table.trajectory_id))[
            :max_trajectories
        ]
        selected[table.config_id] = trajectories
        for trajectory in trajectories:
            timestep, velocity = _trajectory_velocity(
                table,
                trajectory,
                embedding_kind=embedding_kind,
            )
            if not len(velocity):
                continue
            tau = _initiation_timestep(
                table,
                trajectory,
                initiation_column=initiation_column,
                initiation_threshold=initiation_threshold,
                embedding_kind=embedding_kind,
            )
            if max_trajectory_length is not None:
                if tau is None:
                    mask = np.arange(timestep.shape[0]) < max_trajectory_length
                else:
                    mask = (timestep >= tau) & (timestep <= tau + max_trajectory_length)
                timestep = timestep[mask]
                velocity = velocity[mask]
                if not len(velocity):
                    continue
            axis.plot(
                timestep,
                velocity,
                marker="o",
                linewidth=1.4,
                markersize=3.5,
                label=trajectory,
            )
            if tau is not None:
                axis.axvline(tau, linestyle="--", linewidth=1.0, alpha=0.45)
        axis.set_title(table.config_id)
        axis.set_xlabel("timestep")
        axis.set_ylabel("latent velocity")
        axis.grid(alpha=0.25, linewidth=0.6)
        axis.legend(fontsize=8, frameon=False)
    fig.suptitle("Latent step-to-step velocity")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path, selected


def _plot_aggregate(
    *,
    series: list[_VelocitySeries],
    output_path: Path,
    spread: str,
    use_relative_time: bool,
    event_label: str | None = None,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for latent velocity plots.") from exc

    aggregates = _aggregate_series(series, use_relative_time=use_relative_time)
    fig, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    for config_id, (time, mean, std, minimum, maximum) in aggregates.items():
        line = axis.plot(time, mean, linewidth=1.8, label=config_id)[0]
        color = line.get_color()
        if spread == "std":
            lower = mean - std
            upper = mean + std
        elif spread == "minmax":
            lower = minimum
            upper = maximum
        else:
            raise ValueError("spread must be one of: std, minmax")
        axis.fill_between(time, lower, upper, color=color, alpha=0.18, linewidth=0.0)
    if use_relative_time:
        axis.axvline(0.0, color="0.2", linestyle="--", linewidth=1.0, alpha=0.5)
        axis.set_xlabel(f"timesteps since {event_label}")
        title = f"Latent velocity aligned to {event_label}"
    else:
        axis.set_xlabel("timestep")
        title = "Latent velocity over rollout time"
    axis.set_ylabel("latent velocity")
    axis.set_title(title)
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_spaghetti(
    *,
    series: list[_VelocitySeries],
    output_path: Path,
    use_relative_time: bool,
    event_label: str | None = None,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for latent velocity plots.") from exc

    configs = sorted(set(item.config_id for item in series))
    color_map = {config: f"C{index}" for index, config in enumerate(configs)}
    fig, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    seen: set[str] = set()
    for item in series:
        label = item.config_id if item.config_id not in seen else None
        seen.add(item.config_id)
        x = item.relative_timestep if use_relative_time else item.timestep
        axis.plot(
            x,
            item.velocity,
            color=color_map[item.config_id],
            alpha=0.25,
            linewidth=1.0,
            label=label,
        )
    if use_relative_time:
        axis.axvline(0.0, color="0.2", linestyle="--", linewidth=1.0, alpha=0.5)
        axis.set_xlabel(f"timesteps since {event_label}")
    else:
        axis.set_xlabel("timestep")
    axis.set_ylabel("latent velocity")
    axis.set_title("Per-trajectory latent velocity")
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_window_summary(
    *,
    series: list[_VelocitySeries],
    output_path: Path,
    window_start: float,
    window_end: float,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for latent velocity plots.") from exc

    configs = sorted(set(item.config_id for item in series))
    values_by_config: list[np.ndarray] = []
    labels: list[str] = []
    for config_id in configs:
        trajectory_means: list[float] = []
        for item in series:
            if item.config_id != config_id or item.relative_timestep is None:
                continue
            mask = (
                (item.relative_timestep >= window_start)
                & (item.relative_timestep <= window_end)
            )
            if np.any(mask):
                trajectory_means.append(float(np.mean(item.velocity[mask])))
        if trajectory_means:
            values_by_config.append(np.asarray(trajectory_means, dtype=np.float32))
            labels.append(config_id)
    if not values_by_config:
        return None
    fig, axis = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)
    boxplot_kwargs: dict[str, Any] = {"showmeans": True}
    label_key = (
        "tick_labels"
        if "tick_labels" in inspect.signature(axis.boxplot).parameters
        else "labels"
    )
    boxplot_kwargs[label_key] = labels
    axis.boxplot(values_by_config, **boxplot_kwargs)
    axis.set_ylabel("latent velocity")
    axis.set_title(f"Mean velocity over post-init window [{window_start:g}, {window_end:g}]")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_latent_velocity(
    *,
    embedding_files: Iterable[str | Path],
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_trajectories: int = 4,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
    event: EventSpec | None = None,
    spread: str = "std",
    window_start: float = 20.0,
    window_end: float = 40.0,
    formats: Iterable[str] = ("pdf",),
    embedding_kind: str = AUTOREGRESSIVE_KIND,
    max_trajectory_length: int | None = None,
) -> dict[str, Any]:
    """Plot latent step-to-step velocity.

    output_path: legacy per-config grid; initiation_column/threshold draw markers.
    output_dir: aggregate, spaghetti, and (with an event) window-summary figures.
        When ``event`` is given, series are aligned to each trajectory's event.
    """
    if max_trajectories < 1:
        raise ValueError("max_trajectories must be >= 1")
    if max_trajectory_length is not None and max_trajectory_length < 1:
        raise ValueError("max_trajectory_length must be at least 1 when provided.")
    if output_path is None and output_dir is None:
        raise ValueError("Either output_path or output_dir is required.")
    if (initiation_column is None) != (initiation_threshold is None):
        raise ValueError(
            "Both initiation_column and initiation_threshold are required for initiation markers."
        )
    if window_end < window_start:
        raise ValueError("window_end must be >= window_start")
    if embedding_kind not in {"all", "autoregressive", "teacher_forced"}:
        raise ValueError("embedding_kind must be one of: all, autoregressive, teacher_forced")
    normalized_formats = tuple(sorted({str(fmt).lower().lstrip(".") for fmt in formats}))
    if not normalized_formats:
        raise ValueError("At least one output format is required.")
    tables = [load_latent_embedding(path) for path in embedding_files]
    if not tables:
        raise ValueError("At least one embeddings file is required.")

    output_paths: list[str] = []
    selected: dict[str, list[str]] = {}
    if output_path is not None:
        rendered, selected = _plot_velocity_grid(
            tables=tables,
            output_path=Path(output_path).expanduser().resolve(),
            max_trajectories=max_trajectories,
            initiation_column=initiation_column,
            initiation_threshold=initiation_threshold,
            embedding_kind=embedding_kind,
            max_trajectory_length=max_trajectory_length,
        )
        output_paths.append(str(rendered))

    skipped: dict[str, list[str]] = {}
    if output_dir is not None:
        output_root = Path(output_dir).expanduser().resolve()
        series, skipped = _collect_velocity_series(
            tables,
            event=event,
            embedding_kind=embedding_kind,
            max_trajectory_length=max_trajectory_length,
        )
        for fmt in normalized_formats:
            aligned = event is not None
            suffix = f"_since_{event.slug}" if event is not None else ""
            event_label = event.label if event is not None else None
            rendered = _plot_aggregate(
                series=series,
                output_path=output_root / f"latent_velocity{suffix}.{fmt}",
                spread=spread,
                use_relative_time=aligned,
                event_label=event_label,
            )
            output_paths.append(str(rendered))
            rendered = _plot_spaghetti(
                series=series,
                output_path=output_root / f"latent_velocity_spaghetti{suffix}.{fmt}",
                use_relative_time=aligned,
                event_label=event_label,
            )
            output_paths.append(str(rendered))
            if aligned:
                rendered_window = _plot_window_summary(
                    series=series,
                    output_path=output_root / f"latent_velocity_window_summary.{fmt}",
                    window_start=window_start,
                    window_end=window_end,
                )
                if rendered_window is not None:
                    output_paths.append(str(rendered_window))

    return {
        "output_path": output_paths[0] if output_path is not None else None,
        "output_paths": output_paths,
        "output_dir": str(Path(output_dir).expanduser().resolve()) if output_dir is not None else None,
        "config_ids": [table.config_id for table in tables],
        "trajectories": selected,
        "initiation_marker": (
            f"{initiation_column}>={initiation_threshold:g}"
            if initiation_column is not None and initiation_threshold is not None
            else None
        ),
        "aligned_to_event": event is not None and output_dir is not None,
        "event": event.to_dict() if event is not None else None,
        "spread": spread,
        "window_start": window_start,
        "window_end": window_end,
        "embedding_kind": embedding_kind,
        "max_trajectory_length": max_trajectory_length,
        "skipped_trajectories": skipped,
    }

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.latent_projection import (
    CRACK_INIT_DELTA_COLUMN,
    PAIRED_LATENT_DISTANCE_COLUMN,
    LatentEmbeddingTable,
    load_latent_embedding,
)


DRIFT_COLUMN = "latent_l2_to_teacher"
AUTOREGRESSIVE_KIND = "autoregressive"
TEACHER_FORCED_KIND = "teacher_forced"


@dataclass(frozen=True)
class _TrajectoryDrift:
    config_id: str
    trajectory_id: str
    relative_timestep: np.ndarray
    drift: np.ndarray


def _available_drift_column(table: LatentEmbeddingTable) -> str:
    if DRIFT_COLUMN in table.columns:
        return DRIFT_COLUMN
    if PAIRED_LATENT_DISTANCE_COLUMN in table.columns:
        return PAIRED_LATENT_DISTANCE_COLUMN
    raise KeyError(
        f"{table.path} has neither {DRIFT_COLUMN!r} nor "
        f"{PAIRED_LATENT_DISTANCE_COLUMN!r}. Re-run extract-latents with "
        "teacher-forced rows enabled."
    )


def _key(trajectory_id: object, timestep: object) -> tuple[str, float]:
    return str(trajectory_id), float(timestep)


def _crack_init_timestep(
    table: LatentEmbeddingTable,
    *,
    trajectory_id: str,
    delta_cutoff: float,
) -> float | None:
    if CRACK_INIT_DELTA_COLUMN not in table.columns:
        raise KeyError(
            f"{table.path} is missing {CRACK_INIT_DELTA_COLUMN!r}. Re-run "
            "extract-latents with damage references available."
        )
    trajectory_mask = table.trajectory_id == trajectory_id
    autoregressive_mask = table.embedding_kind == AUTOREGRESSIVE_KIND
    mask = trajectory_mask & autoregressive_mask
    if not np.any(mask):
        mask = trajectory_mask
    indices = np.flatnonzero(mask)
    order = np.argsort(table.timestep[indices])
    ordered = indices[order]
    delta = np.asarray(table.columns[CRACK_INIT_DELTA_COLUMN], dtype=np.float32)
    crossing = ordered[np.isfinite(delta[ordered]) & (delta[ordered] > delta_cutoff)]
    if not crossing.size:
        return None
    return float(table.timestep[crossing[0]])


def _teacher_indices_by_key(table: LatentEmbeddingTable) -> dict[tuple[str, float], int]:
    indices = np.flatnonzero(table.embedding_kind == TEACHER_FORCED_KIND)
    return {
        _key(table.trajectory_id[index], table.timestep[index]): int(index)
        for index in indices
    }


def _teacher_step_scales(table: LatentEmbeddingTable) -> dict[str, float]:
    scales: dict[str, float] = {}
    for trajectory_id in sorted(set(str(value) for value in table.trajectory_id)):
        mask = (
            (table.trajectory_id == trajectory_id)
            & (table.embedding_kind == TEACHER_FORCED_KIND)
        )
        indices = np.flatnonzero(mask)
        if indices.size < 2:
            continue
        order = np.argsort(table.timestep[indices])
        embedding = table.embedding[indices[order]]
        step = np.linalg.norm(np.diff(embedding, axis=0), axis=1)
        finite_positive = step[np.isfinite(step) & (step > 0.0)]
        if finite_positive.size:
            scales[trajectory_id] = float(np.mean(finite_positive))
    return scales


def _normalization_denominators(
    table: LatentEmbeddingTable,
    indices: np.ndarray,
    *,
    normalization: str,
) -> np.ndarray:
    if normalization == "raw":
        return np.ones(indices.shape[0], dtype=np.float32)
    teacher_by_key = _teacher_indices_by_key(table)
    if not teacher_by_key:
        raise ValueError(
            f"{table.path} has no teacher_forced rows required for "
            f"{normalization!r} normalization."
        )
    denominators = np.full(indices.shape[0], np.nan, dtype=np.float32)
    if normalization == "teacher-norm":
        for output_index, row_index in enumerate(indices):
            teacher_index = teacher_by_key.get(
                _key(table.trajectory_id[row_index], table.timestep[row_index])
            )
            if teacher_index is not None:
                denominators[output_index] = np.linalg.norm(
                    table.embedding[teacher_index]
                )
    elif normalization == "teacher-step":
        scales = _teacher_step_scales(table)
        for output_index, row_index in enumerate(indices):
            denominators[output_index] = scales.get(
                str(table.trajectory_id[row_index]),
                np.nan,
            )
    else:
        raise ValueError(
            "normalization must be one of: raw, teacher-norm, teacher-step"
        )
    denominators[~np.isfinite(denominators) | (denominators <= 0.0)] = np.nan
    return denominators


def _trajectory_series(
    table: LatentEmbeddingTable,
    *,
    delta_cutoff: float,
    normalization: str,
    max_trajectory_length: int | None = None,
) -> tuple[list[_TrajectoryDrift], list[str], str]:
    if max_trajectory_length is not None and max_trajectory_length < 1:
        raise ValueError("max_trajectory_length must be at least 1 when provided.")
    drift_column = _available_drift_column(table)
    drift_values = np.asarray(table.columns[drift_column], dtype=np.float32)
    series: list[_TrajectoryDrift] = []
    skipped: list[str] = []
    for trajectory_id in sorted(set(str(value) for value in table.trajectory_id)):
        crack_timestep = _crack_init_timestep(
            table,
            trajectory_id=trajectory_id,
            delta_cutoff=delta_cutoff,
        )
        if crack_timestep is None:
            skipped.append(trajectory_id)
            continue
        mask = (
            (table.trajectory_id == trajectory_id)
            & (table.embedding_kind == AUTOREGRESSIVE_KIND)
        )
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            skipped.append(trajectory_id)
            continue
        order = np.argsort(table.timestep[indices])
        ordered = indices[order]
        denominators = _normalization_denominators(
            table,
            ordered,
            normalization=normalization,
        )
        drift = drift_values[ordered] / denominators
        relative_timestep = table.timestep[ordered].astype(np.float32) - crack_timestep
        finite = np.isfinite(relative_timestep) & np.isfinite(drift)
        if max_trajectory_length is not None:
            finite &= (relative_timestep >= 0) & (
                relative_timestep <= max_trajectory_length
            )
        if not np.any(finite):
            skipped.append(trajectory_id)
            continue
        series.append(
            _TrajectoryDrift(
                config_id=table.config_id,
                trajectory_id=trajectory_id,
                relative_timestep=relative_timestep[finite],
                drift=drift[finite].astype(np.float32, copy=False),
            )
        )
    return series, skipped, drift_column


def _aggregate_series(
    series: list[_TrajectoryDrift],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    by_config: dict[str, list[_TrajectoryDrift]] = {}
    for item in series:
        by_config.setdefault(item.config_id, []).append(item)
    aggregates: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for config_id, items in by_config.items():
        times = sorted(
            set(float(value) for item in items for value in item.relative_timestep)
        )
        mean: list[float] = []
        spread: list[float] = []
        minimum: list[float] = []
        maximum: list[float] = []
        for time in times:
            values = np.concatenate(
                [
                    item.drift[item.relative_timestep == time]
                    for item in items
                    if np.any(item.relative_timestep == time)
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


def _plot_aggregate(
    *,
    series: list[_TrajectoryDrift],
    output_path: Path,
    normalization: str,
    spread: str,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for teacher-drift plots.") from exc

    aggregates = _aggregate_series(series)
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
    axis.axvline(0.0, color="0.2", linestyle="--", linewidth=1.0, alpha=0.5)
    axis.set_xlabel("timesteps since crack init")
    axis.set_ylabel(_ylabel(normalization))
    axis.set_title("Autoregressive latent drift from teacher-forced state")
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_spaghetti(
    *,
    series: list[_TrajectoryDrift],
    output_path: Path,
    normalization: str,
) -> Path:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for teacher-drift plots.") from exc

    configs = sorted(set(item.config_id for item in series))
    color_map = {config: f"C{index}" for index, config in enumerate(configs)}
    fig, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    seen: set[str] = set()
    for item in series:
        label = item.config_id if item.config_id not in seen else None
        seen.add(item.config_id)
        axis.plot(
            item.relative_timestep,
            item.drift,
            color=color_map[item.config_id],
            alpha=0.25,
            linewidth=1.0,
            label=label,
        )
    axis.axvline(0.0, color="0.2", linestyle="--", linewidth=1.0, alpha=0.5)
    axis.set_xlabel("timesteps since crack init")
    axis.set_ylabel(_ylabel(normalization))
    axis.set_title("Per-trajectory latent drift from teacher-forced state")
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_window_summary(
    *,
    series: list[_TrajectoryDrift],
    output_path: Path,
    normalization: str,
    window_start: float,
    window_end: float,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for teacher-drift plots.") from exc

    configs = sorted(set(item.config_id for item in series))
    values_by_config: list[np.ndarray] = []
    labels: list[str] = []
    for config_id in configs:
        trajectory_means: list[float] = []
        for item in series:
            if item.config_id != config_id:
                continue
            mask = (
                (item.relative_timestep >= window_start)
                & (item.relative_timestep <= window_end)
            )
            if np.any(mask):
                trajectory_means.append(float(np.mean(item.drift[mask])))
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
    axis.set_ylabel(_ylabel(normalization))
    axis.set_title(f"Mean drift over post-init window [{window_start:g}, {window_end:g}]")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _ylabel(normalization: str) -> str:
    if normalization == "raw":
        return "latent L2 to teacher"
    if normalization == "teacher-norm":
        return "latent L2 to teacher / teacher norm"
    return "latent L2 to teacher / teacher step scale"


def _collect_series(
    tables: list[LatentEmbeddingTable],
    *,
    crack_init_delta_cutoff: float,
    normalization: str,
    max_trajectory_length: int | None = None,
) -> tuple[list[_TrajectoryDrift], dict[str, list[str]], list[str]]:
    all_series: list[_TrajectoryDrift] = []
    skipped: dict[str, list[str]] = {}
    drift_columns: list[str] = []
    for table in tables:
        series, skipped_for_table, drift_column = _trajectory_series(
            table,
            delta_cutoff=crack_init_delta_cutoff,
            normalization=normalization,
            max_trajectory_length=max_trajectory_length,
        )
        all_series.extend(series)
        skipped[table.config_id] = skipped_for_table
        drift_columns.append(drift_column)
    if not all_series:
        raise ValueError(
            "No trajectories could be aligned to crack initiation. Check "
            "delta_d_max values and --crack-init-delta-cutoff."
        )
    return all_series, skipped, drift_columns


def plot_latent_teacher_drift(
    *,
    embedding_files: Iterable[str | Path],
    output_dir: str | Path,
    crack_init_delta_cutoff: float = 0.02,
    normalization: str = "teacher-step",
    spread: str = "std",
    window_start: float = 20.0,
    window_end: float = 40.0,
    formats: Iterable[str] = ("pdf",),
    include_raw_diagnostic: bool = True,
    max_trajectory_length: int | None = None,
) -> dict[str, Any]:
    tables = [load_latent_embedding(path) for path in embedding_files]
    if not tables:
        raise ValueError("At least one embeddings file is required.")
    if window_end < window_start:
        raise ValueError("window_end must be >= window_start")
    if max_trajectory_length is not None and max_trajectory_length < 1:
        raise ValueError("max_trajectory_length must be at least 1 when provided.")
    normalized_formats = tuple(sorted({str(fmt).lower().lstrip(".") for fmt in formats}))
    if not normalized_formats:
        raise ValueError("At least one output format is required.")
    output_root = Path(output_dir).expanduser().resolve()

    series, skipped, drift_columns = _collect_series(
        tables,
        crack_init_delta_cutoff=crack_init_delta_cutoff,
        normalization=normalization,
        max_trajectory_length=max_trajectory_length,
    )
    outputs: list[str] = []
    for fmt in normalized_formats:
        rendered = _plot_aggregate(
            series=series,
            output_path=output_root / f"latent_teacher_drift_since_crack_init.{fmt}",
            normalization=normalization,
            spread=spread,
        )
        outputs.append(str(rendered))
        rendered = _plot_spaghetti(
            series=series,
            output_path=output_root / f"latent_teacher_drift_spaghetti.{fmt}",
            normalization=normalization,
        )
        outputs.append(str(rendered))
        rendered_window = _plot_window_summary(
            series=series,
            output_path=output_root / f"latent_teacher_drift_window_summary.{fmt}",
            normalization=normalization,
            window_start=window_start,
            window_end=window_end,
        )
        if rendered_window is not None:
            outputs.append(str(rendered_window))

    raw_outputs: list[str] = []
    if include_raw_diagnostic and normalization != "raw":
        raw_series, _raw_skipped, _raw_drift_columns = _collect_series(
            tables,
            crack_init_delta_cutoff=crack_init_delta_cutoff,
            normalization="raw",
            max_trajectory_length=max_trajectory_length,
        )
        for fmt in normalized_formats:
            rendered = _plot_aggregate(
                series=raw_series,
                output_path=output_root / f"latent_teacher_drift_since_crack_init_raw.{fmt}",
                normalization="raw",
                spread=spread,
            )
            outputs.append(str(rendered))
            raw_outputs.append(str(rendered))

    return {
        "output_dir": str(output_root),
        "output_paths": outputs,
        "raw_diagnostic_paths": raw_outputs,
        "config_ids": [table.config_id for table in tables],
        "drift_columns": drift_columns,
        "normalization": normalization,
        "spread": spread,
        "crack_init_delta_cutoff": crack_init_delta_cutoff,
        "window_start": window_start,
        "window_end": window_end,
        "max_trajectory_length": max_trajectory_length,
        "skipped_trajectories": skipped,
        "num_trajectory_series": len(series),
    }

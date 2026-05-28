from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_DUMP_NAME_PATTERN = re.compile(
    r"^ypred_(?P<prefix>.+)_(?P<split>valid|test)_epoch(?P<epoch>\d+)_rank(?P<rank>\d+)_(?P<shard>\d+)\.npy$"
)


@dataclass(frozen=True)
class RolloutDumpPair:
    ypred_path: Path
    yref_path: Path
    epoch: int
    rank: int
    shard: int


def _load_dump(path: Path) -> np.ndarray:
    array = np.load(path)
    if array.ndim < 4:
        raise ValueError(f"Expected a rollout dump with time and spatial axes, got {array.shape}")
    return array


def _load_sample_rollout(array: np.ndarray, sample_index: int) -> np.ndarray:
    if sample_index < 0 or sample_index >= array.shape[0]:
        raise IndexError(f"sample-index {sample_index} is out of range for shape {array.shape}")
    return np.asarray(array[sample_index])


def _select_final_field(sample_rollout: np.ndarray, channel_index: int) -> np.ndarray:
    selected = np.asarray(sample_rollout)
    if selected.ndim < 3:
        raise ValueError(
            f"Expected a rollout with time and spatial axes after sample selection, got {selected.shape}"
        )
    selected = selected[-1]
    while selected.ndim > 2:
        if selected.shape[-1] == 1:
            selected = selected[..., 0]
        else:
            if channel_index < 0 or channel_index >= selected.shape[-1]:
                raise IndexError(
                    f"channel-index {channel_index} is out of range for frame shape {sample_rollout.shape}"
                )
            selected = selected[..., channel_index]
    if selected.ndim != 2:
        raise ValueError(f"Expected a 2D field after reduction, got {selected.shape}")
    return np.asarray(selected)


def _finite_range(frames: list[np.ndarray]) -> tuple[float, float] | None:
    finite_values = [np.asarray(frame)[np.isfinite(frame)] for frame in frames]
    finite_values = [values for values in finite_values if values.size > 0]
    if not finite_values:
        return None
    return min(float(values.min()) for values in finite_values), max(float(values.max()) for values in finite_values)


def _discover_dump_pairs(dump_dir: Path, *, split: str, epoch: int | None) -> list[RolloutDumpPair]:
    pairs: list[RolloutDumpPair] = []
    for ypred_path in dump_dir.glob(f"ypred_*_{split}_epoch*.npy"):
        match = _DUMP_NAME_PATTERN.match(ypred_path.name)
        if match is None:
            continue
        parsed_epoch = int(match.group("epoch"))
        if epoch is not None and parsed_epoch != epoch:
            continue
        yref_path = ypred_path.with_name("yref_" + ypred_path.name[len("ypred_"):])
        if not yref_path.exists():
            continue
        pairs.append(
            RolloutDumpPair(
                ypred_path=ypred_path,
                yref_path=yref_path,
                epoch=parsed_epoch,
                rank=int(match.group("rank")),
                shard=int(match.group("shard")),
            )
        )
    if not pairs:
        if epoch is not None:
            raise FileNotFoundError(f"No rollout dumps found for split={split!r} epoch={epoch} in {dump_dir}")
        raise FileNotFoundError(f"No rollout dumps found for split={split!r} in {dump_dir}")
    if epoch is None:
        latest_epoch = max(pair.epoch for pair in pairs)
        pairs = [pair for pair in pairs if pair.epoch == latest_epoch]
    return sorted(pairs, key=lambda pair: (pair.rank, pair.shard, pair.ypred_path.name))


def _plot_panel(
    axis: Any,
    image: np.ndarray,
    *,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
) -> Any:
    rendered = axis.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    return rendered


def render_rollout_field_comparison_pdf(
    *,
    dump_dir: Path,
    split: str = "test",
    epoch: int | None = None,
    max_samples: int = 10,
    channel_index: int = 0,
    output_pdf: Path | None = None,
) -> Path:
    if split not in {"valid", "test"}:
        raise ValueError("split must be either 'valid' or 'test'")
    if max_samples < 1:
        raise ValueError("max-samples must be >= 1")

    resolved_dump_dir = dump_dir.expanduser().resolve()
    if not resolved_dump_dir.exists():
        raise FileNotFoundError(f"Dump directory does not exist: {resolved_dump_dir}")

    dump_pairs = _discover_dump_pairs(resolved_dump_dir, split=split, epoch=epoch)

    predicted_frames: list[np.ndarray] = []
    actual_frames: list[np.ndarray] = []
    sample_labels: list[tuple[str, int]] = []

    for pair in dump_pairs:
        predicted_array = _load_dump(pair.ypred_path)
        actual_array = _load_dump(pair.yref_path)
        if predicted_array.shape != actual_array.shape:
            raise ValueError(
                f"Prediction/reference dump shapes differ for {pair.ypred_path.name}: {predicted_array.shape} != {actual_array.shape}"
            )
        sample_count = min(predicted_array.shape[0], max_samples - len(predicted_frames))
        for sample_index in range(sample_count):
            predicted_rollout = _load_sample_rollout(predicted_array, sample_index)
            actual_rollout = _load_sample_rollout(actual_array, sample_index)
            predicted_frame = _select_final_field(predicted_rollout, channel_index)
            actual_frame = _select_final_field(actual_rollout, channel_index)
            predicted_frames.append(predicted_frame)
            actual_frames.append(actual_frame)
            sample_labels.append((pair.ypred_path.stem, sample_index))
        if len(predicted_frames) >= max_samples:
            break

    if not predicted_frames:
        raise ValueError(f"No samples were selected from {resolved_dump_dir}")

    diff_frames = [predicted - actual for predicted, actual in zip(predicted_frames, actual_frames)]
    rel_frames = [np.abs(predicted - actual) / np.maximum(np.abs(actual), 1e-8) for predicted, actual in zip(predicted_frames, actual_frames)]

    predicted_range = _finite_range([*predicted_frames, *actual_frames])
    if predicted_range is None:
        predicted_range = (0.0, 1.0)
    diff_range = _finite_range(diff_frames)
    if diff_range is None:
        diff_range = (-1.0, 1.0)
    rel_range = _finite_range(rel_frames)
    if rel_range is None:
        rel_range = (0.0, 1.0)

    pred_vmin, pred_vmax = predicted_range
    diff_limit = max(abs(diff_range[0]), abs(diff_range[1]))
    if diff_limit == 0.0:
        diff_limit = 1e-6
    rel_vmin, rel_vmax = rel_range
    if np.isclose(rel_vmin, rel_vmax):
        rel_vmax = rel_vmin + 1e-6

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for rollout field plots. Install with `pip install matplotlib`."
        ) from exc

    row_count = len(predicted_frames)
    fig, axes = plt.subplots(
        nrows=row_count,
        ncols=4,
        figsize=(18.0, max(4.0, 4.0 * row_count)),
        squeeze=False,
        constrained_layout=True,
    )

    panel_titles = ("predicted", "actual", "difference", "relative error")
    panel_cmaps = ("viridis", "viridis", "RdBu_r", "magma")

    for row_index, (predicted_frame, actual_frame, diff_frame, rel_frame, sample_label) in enumerate(
        zip(predicted_frames, actual_frames, diff_frames, rel_frames, sample_labels)
    ):
        row_axes = axes[row_index]
        row_axes[0].set_ylabel(f"sample {sample_label[1]}\n{sample_label[0]}")
        rendered_axes = (
            _plot_panel(row_axes[0], predicted_frame, title=panel_titles[0] if row_index == 0 else "", cmap=panel_cmaps[0], vmin=pred_vmin, vmax=pred_vmax),
            _plot_panel(row_axes[1], actual_frame, title=panel_titles[1] if row_index == 0 else "", cmap=panel_cmaps[1], vmin=pred_vmin, vmax=pred_vmax),
            _plot_panel(row_axes[2], diff_frame, title=panel_titles[2] if row_index == 0 else "", cmap=panel_cmaps[2], vmin=-diff_limit, vmax=diff_limit),
            _plot_panel(row_axes[3], rel_frame, title=panel_titles[3] if row_index == 0 else "", cmap=panel_cmaps[3], vmin=rel_vmin, vmax=rel_vmax),
        )
        for axis, image in zip(row_axes, rendered_axes):
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    epoch_label = f"epoch{epoch}" if epoch is not None else f"latest_epoch{dump_pairs[0].epoch}"
    fig.suptitle(
        f"Rollout field comparison: split={split}, {epoch_label}, channel={channel_index}",
        fontsize=14,
    )

    if output_pdf is None:
        output_pdf = resolved_dump_dir / f"rollout_field_comparison_{split}_{epoch_label}_channel{channel_index}.pdf"
    output_pdf = output_pdf.expanduser().resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, format="pdf")
    plt.close(fig)
    return output_pdf
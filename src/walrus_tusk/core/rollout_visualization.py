from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np

from walrus_tusk.core.artifacts import resolve_manifest_artifact_path
from walrus_tusk.core.dump_discovery import (
    _latest_walrus_prediction_dump,
    _matching_reference_dump,
)


def rollout_visualization_formats(pipeline_cfg: dict[str, Any]) -> set[str]:
    raw_format = pipeline_cfg.get("rollout_visualization_format")
    if raw_format is not None:
        if not isinstance(raw_format, str):
            raise ValueError(
                "pipeline.rollout_visualization_format must be one of: none, gif, mp4, both"
            )
        selected = raw_format.strip().lower()
        if selected in {"", "none", "false", "off"}:
            return set()
        if selected == "both":
            return {"gif", "mp4"}
        if selected in {"gif", "mp4"}:
            return {selected}
        raise ValueError(
            "pipeline.rollout_visualization_format must be one of: none, gif, mp4, both"
        )

    formats: set[str] = set()
    if bool(pipeline_cfg.get("make_gif_after_train", False)):
        formats.add("gif")
    if bool(pipeline_cfg.get("make_mp4_after_train", False)):
        formats.add("mp4")
    return formats


def run_post_train_rollout_enabled(pipeline_cfg: dict[str, Any]) -> bool:
    if "run_post_train_rollout" in pipeline_cfg:
        return bool(pipeline_cfg["run_post_train_rollout"])
    return bool(pipeline_cfg.get("run_rollout_after_train", False))


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for rollout visualization.") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping at root of {path}")
    return payload


def _manifest_path_from_payload(manifest: dict[str, Any]) -> Path:
    raw_path = manifest.get("manifest_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(
            "Manifest must include variable_field_names or manifest_path for effective config lookup."
        )
    return Path(raw_path).expanduser().resolve()


def _effective_config_path_from_manifest(manifest: dict[str, Any]) -> Path:
    return resolve_manifest_artifact_path(
        manifest,
        manifest_path=_manifest_path_from_payload(manifest),
        path_keys=("effective_config", "effective_walrus_config", "walrus_config"),
        legacy_keys=("effective_config_path", "effective_walrus_config_path", "walrus_config_path"),
        default_filenames=("effective_config.yaml",),
    )


def _field_names_from_mapping(payload: dict[str, Any], *, source: str) -> list[str] | None:
    field_names = payload.get("variable_field_names")
    if field_names is None:
        return None
    if not isinstance(field_names, list) or not all(isinstance(name, str) for name in field_names):
        raise ValueError(f"{source} variable_field_names must define rollout channel order.")
    return [str(name) for name in field_names]


def resolve_dump_field_names(manifest: dict[str, Any]) -> list[str]:
    manifest_field_names = _field_names_from_mapping(manifest, source="Manifest")
    if manifest_field_names is not None:
        return manifest_field_names

    effective_config = _load_yaml(_effective_config_path_from_manifest(manifest))
    walrus_tusk_cfg = effective_config.get("walrus_tusk")
    if not isinstance(walrus_tusk_cfg, dict):
        raise ValueError("Effective config must include walrus_tusk metadata.")
    field_names = _field_names_from_mapping(
        walrus_tusk_cfg,
        source="Effective config walrus_tusk",
    )
    if field_names is None:
        raise ValueError("Effective config walrus_tusk.variable_field_names must define rollout channel order.")
    return field_names


def resolve_visualization_field(
    *,
    manifest: dict[str, Any] | None,
    visualization_field: str | None,
) -> str:
    """Return the requested field, or the first variable field when None."""

    if visualization_field:
        return str(visualization_field)
    if manifest is None:
        raise ValueError(
            "Rollout visualization requires a manifest with variable_field_names or a resolvable effective config."
        )
    variable_field_names = resolve_dump_field_names(manifest)
    if not variable_field_names:
        raise ValueError("No variable fields are available to visualize.")
    return variable_field_names[0]


def visualization_channel_index(
    *,
    manifest: dict[str, Any] | None,
    visualization_field: str | None,
    default_channel_on_missing_fields: bool = False,
    log: Callable[[str], None] | None = None,
) -> int:
    if manifest is None:
        raise ValueError(
            "Rollout visualization requires a manifest with variable_field_names or a resolvable effective config."
        )
    if default_channel_on_missing_fields and log is not None:
        log("Ignoring deprecated default_channel_on_missing_fields=True; channel order is required.")

    variable_field_names = resolve_dump_field_names(manifest)
    if visualization_field is None:
        return 0
    if visualization_field not in variable_field_names:
        raise ValueError(
            f"Field {visualization_field!r} is not in effective config variable_field_names: "
            f"{variable_field_names}"
        )
    return variable_field_names.index(visualization_field)


def _frame_to_2d(frame: np.ndarray) -> np.ndarray:
    reduced = np.asarray(frame)
    while reduced.ndim > 2:
        axis_size = reduced.shape[-1]
        if axis_size == 1:
            reduced = reduced[..., 0]
        else:
            reduced = np.take(reduced, indices=axis_size // 2, axis=-1)
    if reduced.ndim != 2:
        raise ValueError(f"Expected frame to reduce to 2D, got shape {frame.shape}")
    return reduced


def _render_frame_png(
    frame_2d: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    title: str,
    fig_width: float = 5.0,
    fig_height: float = 4.0,
    dpi: int = 150,
    cmap: str = "viridis",
) -> bytes:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for rollout visualization. Install with `pip install matplotlib`."
        ) from exc

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    im = ax.imshow(frame_2d, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def _select_sample(array: np.ndarray, sample_index: int) -> np.ndarray:
    if array.ndim >= 5:
        if sample_index >= array.shape[0]:
            raise IndexError(
                f"sample-index {sample_index} is out of range for shape {array.shape}"
            )
        return np.asarray(array[sample_index])
    return array


def _select_channel(frame: np.ndarray, channel_index: int) -> np.ndarray:
    reduced = np.asarray(frame)
    if reduced.ndim >= 3:
        channel_count = reduced.shape[-1]
        if channel_count == 1:
            reduced = reduced[..., 0]
        else:
            if channel_index >= channel_count:
                raise IndexError(
                    f"channel-index {channel_index} is out of range for frame shape {frame.shape}"
                )
            reduced = reduced[..., channel_index]
    return _frame_to_2d(reduced)


def _trajectory_frames(
    trajectory: np.ndarray,
    *,
    sample_index: int,
    channel_index: int,
    start: int,
    stop: int | None,
    stride: int,
) -> list[np.ndarray]:
    selected = _select_sample(np.asarray(trajectory), sample_index)
    if selected.ndim < 3:
        raise ValueError(f"Expected trajectory with time and spatial axes, got {selected.shape}")
    time_count = selected.shape[0]
    stop = time_count if stop is None else min(stop, time_count)
    if start < 0 or start >= stop:
        raise ValueError(f"Invalid frame range start={start}, stop={stop}")
    if stride < 1:
        raise ValueError("--stride must be >= 1")
    return [_select_channel(selected[t], channel_index) for t in range(start, stop, stride)]


def _render_comparison_png(
    *,
    ref: np.ndarray,
    pred: np.ndarray,
    step: int,
    cmap: str,
    vmin: float,
    vmax: float,
    error_vmax: float,
    fig_width: float,
    fig_height: float,
    dpi: int,
) -> bytes:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for video rendering. Install with `pip install matplotlib`."
        ) from exc

    fig, axes = plt.subplots(1, 3, figsize=(fig_width, fig_height), constrained_layout=True)
    panels = (
        ("ground truth", ref, cmap, vmin, vmax),
        ("walrus", pred, cmap, vmin, vmax),
        ("abs error", np.abs(pred - ref), "magma", 0.0, error_vmax),
    )
    for ax, (title, image, panel_cmap, panel_vmin, panel_vmax) in zip(axes, panels):
        im = ax.imshow(
            image,
            cmap=panel_cmap,
            origin="lower",
            vmin=panel_vmin,
            vmax=panel_vmax,
        )
        ax.set_title(f"{title} step {step}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    plt.close(fig)
    return buffer.getvalue()


def _render_panel_png(
    *,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    fig_width: float,
    fig_height: float,
    dpi: int,
) -> bytes:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for image rendering. Install with `pip install matplotlib`."
        ) from exc

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    im = ax.imshow(
        image,
        cmap=cmap,
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    plt.close(fig)
    return buffer.getvalue()


def _rendered_images_from_png_bytes(rendered_png_bytes: list[bytes]) -> list[np.ndarray]:
    try:
        import imageio.v2 as imageio  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "imageio is required for video output. Install with `pip install imageio[ffmpeg]`."
        ) from exc
    return [np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes]


def _write_png(path: Path, png_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def _sanitize_for_display(frame: np.ndarray, *, fill_value: float) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(frame, dtype=np.float32),
        nan=fill_value,
        posinf=fill_value,
        neginf=fill_value,
    )


def _finite_range(frames: list[np.ndarray]) -> tuple[float, float] | None:
    finite_values = [np.asarray(frame)[np.isfinite(frame)] for frame in frames]
    finite_values = [values for values in finite_values if values.size > 0]
    if not finite_values:
        return None
    mins = [float(values.min()) for values in finite_values]
    maxs = [float(values.max()) for values in finite_values]
    return min(mins), max(maxs)


def _write_video(output_path: Path, rendered_images: list[np.ndarray], *, fps: float, speed: float) -> None:
    try:
        import imageio.v2 as imageio  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "imageio is required for video output. Install with `pip install imageio[ffmpeg]`."
        ) from exc
    effective_fps = fps * speed
    if effective_fps <= 0:
        raise ValueError("--fps * --speed must be > 0")
    if output_path.suffix.lower() == ".gif":
        imageio.mimsave(output_path, rendered_images, duration=1.0 / effective_fps)
    else:
        imageio.mimsave(output_path, rendered_images, fps=effective_fps)


def _write_panel_images(
    *,
    image_output_dir: Path,
    pred_frames: list[np.ndarray],
    ref_frames: list[np.ndarray],
    errors: list[np.ndarray],
    start: int,
    stride: int,
    cmap: str,
    vmin: float,
    vmax: float,
    error_vmax: float,
    fig_width: float,
    fig_height: float,
    dpi: int,
) -> None:
    for idx, (pred_frame, ref_frame, error_frame) in enumerate(
        zip(pred_frames, ref_frames, errors)
    ):
        step = start + idx * stride
        panels = (
            ("ground_truth", ref_frame, cmap, vmin, vmax),
            ("predicted", pred_frame, cmap, vmin, vmax),
            ("error", error_frame, "magma", 0.0, error_vmax),
        )
        for name, image, panel_cmap, panel_vmin, panel_vmax in panels:
            _write_png(
                image_output_dir / f"step_{step:06d}_{name}.png",
                _render_panel_png(
                    image=image,
                    title=f"{name.replace('_', ' ')} step {step}",
                    cmap=panel_cmap,
                    vmin=panel_vmin,
                    vmax=panel_vmax,
                    fig_width=fig_width,
                    fig_height=fig_height,
                    dpi=dpi,
                ),
            )


def render_video(
    *,
    ypred_path: Path,
    yref_path: Path,
    output_path: Path,
    sample_index: int = 0,
    channel_index: int = 0,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    fps: float = 3.0,
    speed: float = 1.0,
    fig_width: float = 12.0,
    fig_height: float = 4.0,
    dpi: int = 150,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    error_vmax: float | None = None,
    image_output_dir: Path | None = None,
) -> Path:
    pred = np.load(ypred_path)
    ref = np.load(yref_path)
    pred_frames = _trajectory_frames(
        pred,
        sample_index=sample_index,
        channel_index=channel_index,
        start=start,
        stop=stop,
        stride=stride,
    )
    ref_frames = _trajectory_frames(
        ref,
        sample_index=sample_index,
        channel_index=channel_index,
        start=start,
        stop=stop,
        stride=stride,
    )
    if len(pred_frames) != len(ref_frames):
        frame_count = min(len(pred_frames), len(ref_frames))
        warnings.warn(
            "Prediction/reference frame counts differ after frame selection; "
            f"rendering the first {frame_count} paired frames "
            f"({len(pred_frames)} prediction, {len(ref_frames)} reference).",
            RuntimeWarning,
            stacklevel=2,
        )
        pred_frames = pred_frames[:frame_count]
        ref_frames = ref_frames[:frame_count]
    if not pred_frames:
        raise ValueError("No frames selected for rendering")

    value_frames = [*pred_frames, *ref_frames]
    if vmin is None or vmax is None:
        finite_range = _finite_range(value_frames)
    else:
        finite_range = None
    if vmin is None:
        if finite_range is None:
            warnings.warn(
                "All selected prediction/reference frames are non-finite; using fallback display range [0, 1].",
                RuntimeWarning,
                stacklevel=2,
            )
            resolved_vmin = 0.0
        else:
            resolved_vmin = finite_range[0]
    else:
        resolved_vmin = vmin
    if vmax is None:
        resolved_vmax = 1.0 if finite_range is None else finite_range[1]
    else:
        resolved_vmax = vmax
    if np.isclose(resolved_vmin, resolved_vmax):
        resolved_vmax = resolved_vmin + 1e-6

    pred_frames_clean = [
        _sanitize_for_display(frame, fill_value=resolved_vmin) for frame in pred_frames
    ]
    ref_frames_clean = [
        _sanitize_for_display(frame, fill_value=resolved_vmin) for frame in ref_frames
    ]
    errors = [
        np.abs(pred_frame - ref_frame)
        for pred_frame, ref_frame in zip(pred_frames_clean, ref_frames_clean)
    ]
    resolved_error_vmax = (
        max(float(error.max()) for error in errors)
        if error_vmax is None
        else error_vmax
    )
    if np.isclose(resolved_error_vmax, 0.0):
        resolved_error_vmax = 1e-6

    if image_output_dir is not None:
        _write_panel_images(
            image_output_dir=image_output_dir,
            pred_frames=pred_frames_clean,
            ref_frames=ref_frames_clean,
            errors=errors,
            start=start,
            stride=stride,
            cmap=cmap,
            vmin=resolved_vmin,
            vmax=resolved_vmax,
            error_vmax=resolved_error_vmax,
            fig_width=fig_width / 3.0,
            fig_height=fig_height,
            dpi=dpi,
        )

    rendered_png_bytes = [
        _render_comparison_png(
            ref=ref_frame,
            pred=pred_frame,
            step=start + idx * stride,
            cmap=cmap,
            vmin=resolved_vmin,
            vmax=resolved_vmax,
            error_vmax=resolved_error_vmax,
            fig_width=fig_width,
            fig_height=fig_height,
            dpi=dpi,
        )
        for idx, (pred_frame, ref_frame) in enumerate(zip(pred_frames_clean, ref_frames_clean))
    ]
    rendered_images = _rendered_images_from_png_bytes(rendered_png_bytes)
    _write_video(output_path, rendered_images, fps=fps, speed=speed)
    return output_path


def render_walrus_dump_visualizations(
    *,
    output_dir: Path,
    manifest: dict[str, Any] | None,
    visualization_formats: set[str],
    visualization_field: str,
    default_channel_on_missing_fields: bool = False,
    log: Callable[[str], None] | None = None,
) -> list[Path]:
    if not visualization_formats:
        if log is not None:
            log("no rollout visualization format requested")
        return []

    ypred_path = _latest_walrus_prediction_dump(output_dir)
    if ypred_path is None:
        if log is not None:
            log("Warning: no Walrus ypred_*.npy dumps found under rollout output, visualization skipped")
        return []

    yref_path = _matching_reference_dump(ypred_path)
    channel_index = visualization_channel_index(
        manifest=manifest,
        visualization_field=visualization_field,
        default_channel_on_missing_fields=default_channel_on_missing_fields,
        log=log,
    )
    rendered_paths: list[Path] = []
    for fmt in sorted(visualization_formats):
        rendered_path = ypred_path.with_name(
            f"{ypred_path.stem}_{visualization_field}_comparison.{fmt}"
        )
        render_video(
            ypred_path=ypred_path,
            yref_path=yref_path,
            output_path=rendered_path,
            channel_index=channel_index,
        )
        if log is not None:
            log(f"Wrote {fmt.upper()} to {rendered_path}")
        rendered_paths.append(rendered_path)
    return rendered_paths


def render_rollout_npz_visualizations(
    *,
    input_npz_path: Path,
    field_name: str,
    output_dir: Path,
    formats: set[str],
    fps: float = 3.0,
    speed: float = 1.0,
    fig_width: float = 5.0,
    fig_height: float = 4.0,
    dpi: int = 150,
    cmap: str = "viridis",
) -> dict[str, Any]:
    with np.load(input_npz_path) as payload:
        if field_name not in payload:
            raise ValueError(
                f"Field '{field_name}' not found in rollout NPZ. Available keys: {list(payload.keys())}"
            )
        rollout = np.asarray(payload[field_name])

    if rollout.ndim < 3:
        raise ValueError(
            f"Expected rollout field '{field_name}' to include time and spatial dimensions, got shape {rollout.shape}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_2d = [_frame_to_2d(rollout[t]) for t in range(rollout.shape[0])]
    finite_range = _finite_range(frames_2d)
    if finite_range is None:
        warnings.warn(
            "All selected rollout NPZ frames are non-finite; using fallback display range [0, 1].",
            RuntimeWarning,
            stacklevel=2,
        )
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = finite_range
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6

    rendered_png_bytes: list[bytes] = []
    for t, frame_2d in enumerate(frames_2d):
        frame_display = _sanitize_for_display(frame_2d, fill_value=vmin)
        png_bytes = _render_frame_png(
            frame_display,
            vmin=vmin,
            vmax=vmax,
            title=f"{field_name} step {t}",
            fig_width=fig_width,
            fig_height=fig_height,
            dpi=dpi,
            cmap=cmap,
        )
        png_path = output_dir / f"{field_name}_step_{t:04d}.png"
        png_path.write_bytes(png_bytes)
        rendered_png_bytes.append(png_bytes)

    outputs: dict[str, Any] = {
        "png_count": len(rendered_png_bytes),
        "output_dir": str(output_dir),
    }
    if not formats:
        return outputs

    rendered_images = _rendered_images_from_png_bytes(rendered_png_bytes)
    if "gif" in formats:
        gif_path = output_dir / f"{field_name}.gif"
        _write_video(gif_path, rendered_images, fps=fps, speed=speed)
        outputs["gif_path"] = str(gif_path)
    if "mp4" in formats:
        mp4_path = output_dir / f"{field_name}.mp4"
        _write_video(mp4_path, rendered_images, fps=fps, speed=speed)
        outputs["mp4_path"] = str(mp4_path)
    return outputs

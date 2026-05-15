from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np

from walrus_tusk.phase_field.cli.visualize_phase_field_rollout import _frame_to_2d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Render post-hoc phase-field rollout videos from Walrus ypred/yref dumps"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--dump-dir",
        default=None,
        help="Directory containing ypred_*.npy and yref_*.npy dumps.",
    )
    inputs.add_argument(
        "--ypred-npy",
        default=None,
        help="Prediction dump written by Walrus dump_prediction_to_disk.",
    )
    parser.add_argument(
        "--yref-npy",
        default=None,
        help="Ground-truth dump. Inferred from --ypred-npy or --dump-dir when omitted.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output video path. Defaults next to the prediction dump.",
    )
    parser.add_argument(
        "--format",
        choices=("mp4", "gif"),
        default="mp4",
        help="Output format when --output is omitted.",
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--channel-index", type=int, default=0)
    parser.add_argument("--start", type=int, default=0, help="First time step to render.")
    parser.add_argument("--stop", type=int, default=None, help="Stop time step, exclusive.")
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth frame.")
    parser.add_argument("--fps", type=float, default=3.0, help="Base playback FPS.")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback multiplier applied to --fps, e.g. 2.0 is twice as fast.",
    )
    parser.add_argument("--fig-width", type=float, default=12.0, help="Figure width in inches.")
    parser.add_argument("--fig-height", type=float, default=4.0, help="Figure height in inches.")
    parser.add_argument("--dpi", type=int, default=150, help="Rendered frame DPI.")
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument(
        "--error-vmax",
        type=float,
        default=None,
        help="Upper color limit for abs-error panel.",
    )
    return parser


def _latest_prediction_dump(dump_dir: Path) -> Path:
    candidates = sorted(
        dump_dir.glob("ypred_*.npy"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No ypred_*.npy dumps found in {dump_dir}")
    return candidates[0]


def _matching_reference_dump(ypred_path: Path) -> Path:
    if not ypred_path.name.startswith("ypred_"):
        raise ValueError(f"Cannot infer yref path from non-ypred file: {ypred_path}")
    yref_path = ypred_path.with_name("yref_" + ypred_path.name[len("ypred_"):])
    if not yref_path.exists():
        raise FileNotFoundError(f"Matching yref dump not found: {yref_path}")
    return yref_path


def _resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.dump_dir:
        ypred_path = _latest_prediction_dump(Path(args.dump_dir).expanduser().resolve())
    else:
        ypred_path = Path(args.ypred_npy).expanduser().resolve()
    if not ypred_path.exists():
        raise FileNotFoundError(f"Prediction dump not found: {ypred_path}")

    yref_path = (
        Path(args.yref_npy).expanduser().resolve()
        if args.yref_npy
        else _matching_reference_dump(ypred_path)
    )
    if not yref_path.exists():
        raise FileNotFoundError(f"Reference dump not found: {yref_path}")

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else ypred_path.with_name(f"{ypred_path.stem}_comparison.{args.format}")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return ypred_path, yref_path, output_path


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
    return [
        _select_channel(selected[t], channel_index)
        for t in range(start, stop, stride)
    ]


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
        raise ValueError(
            f"Prediction/reference frame counts differ: {len(pred_frames)} != {len(ref_frames)}"
        )
    if not pred_frames:
        raise ValueError("No frames selected for rendering")

    value_frames = [*pred_frames, *ref_frames]
    resolved_vmin = min(float(frame.min()) for frame in value_frames) if vmin is None else vmin
    resolved_vmax = max(float(frame.max()) for frame in value_frames) if vmax is None else vmax
    if np.isclose(resolved_vmin, resolved_vmax):
        resolved_vmax = resolved_vmin + 1e-6
    errors = [
        np.abs(pred_frame - ref_frame)
        for pred_frame, ref_frame in zip(pred_frames, ref_frames)
    ]
    resolved_error_vmax = (
        max(float(error.max()) for error in errors)
        if error_vmax is None
        else error_vmax
    )
    if np.isclose(resolved_error_vmax, 0.0):
        resolved_error_vmax = 1e-6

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
        for idx, (pred_frame, ref_frame) in enumerate(zip(pred_frames, ref_frames))
    ]

    try:
        import imageio.v2 as imageio  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "imageio is required for video output. Install with `pip install imageio[ffmpeg]`."
        ) from exc

    rendered_images = [np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes]
    effective_fps = fps * speed
    if effective_fps <= 0:
        raise ValueError("--fps * --speed must be > 0")
    if output_path.suffix.lower() == ".gif":
        imageio.mimsave(output_path, rendered_images, duration=1.0 / effective_fps)
    else:
        imageio.mimsave(output_path, rendered_images, fps=effective_fps)
    return output_path


def main() -> None:
    args = build_parser().parse_args()
    ypred_path, yref_path, output_path = _resolve_inputs(args)
    rendered_path = render_video(
        ypred_path=ypred_path,
        yref_path=yref_path,
        output_path=output_path,
        sample_index=args.sample_index,
        channel_index=args.channel_index,
        start=args.start,
        stop=args.stop,
        stride=args.stride,
        fps=args.fps,
        speed=args.speed,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        dpi=args.dpi,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
        error_vmax=args.error_vmax,
    )
    print(f"[phase-field-video] wrote_video={rendered_path}")


if __name__ == "__main__":
    main()

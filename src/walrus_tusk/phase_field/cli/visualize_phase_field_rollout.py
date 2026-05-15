from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np


def _load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required. Install with `pip install pyyaml`.") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config {path}")
    return data


def _resolve_npz_path(config_path: Path | None, input_npz: str | None) -> Path:
    if input_npz:
        return Path(input_npz).expanduser().resolve()
    if config_path is None:
        raise ValueError("Provide either --input-npz or --config")
    cfg = _load_yaml(config_path)
    inference_cfg = cfg.get("inference", {})
    if not isinstance(inference_cfg, dict):
        raise ValueError("Config field 'inference' must be a mapping")
    output_npz = inference_cfg.get("output_npz")
    if not isinstance(output_npz, str) or not output_npz:
        raise ValueError(
            "Config field 'inference.output_npz' must be set when using --config"
        )
    return Path(output_npz).expanduser().resolve()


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Create PNGs/GIFs from rollout NPZ outputs")
    parser.add_argument("--config", default=None, help="Optional rollout YAML config")
    parser.add_argument("--input-npz", default=None, help="Optional rollout NPZ override")
    parser.add_argument("--field", default="damage", help="Field key to visualize")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory override. Defaults next to the input NPZ.",
    )
    parser.add_argument(
        "--make-gif",
        action="store_true",
        help="Also write an animated GIF when imageio is available.",
    )
    parser.add_argument(
        "--make-mp4",
        action="store_true",
        help="Also write an MP4 when imageio/ffmpeg is available.",
    )
    parser.add_argument("--fps", type=float, default=3.0, help="Base playback FPS for MP4/GIF.")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback multiplier applied to --fps, e.g. 2.0 is twice as fast.",
    )
    parser.add_argument("--fig-width", type=float, default=5.0, help="Figure width in inches.")
    parser.add_argument("--fig-height", type=float, default=4.0, help="Figure height in inches.")
    parser.add_argument("--dpi", type=int, default=150, help="Rendered frame DPI.")
    parser.add_argument("--cmap", default="viridis")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = (
        Path(args.config).expanduser().resolve() if isinstance(args.config, str) and args.config else None
    )
    input_npz_path = _resolve_npz_path(config_path, args.input_npz)
    if not input_npz_path.exists():
        raise FileNotFoundError(f"Rollout NPZ not found: {input_npz_path}")

    with np.load(input_npz_path) as payload:
        if args.field not in payload:
            raise ValueError(
                f"Field '{args.field}' not found in rollout NPZ. Available keys: {list(payload.keys())}"
            )
        rollout = np.asarray(payload[args.field])

    if rollout.ndim < 3:
        raise ValueError(
            f"Expected rollout field '{args.field}' to include time and spatial dimensions, got shape {rollout.shape}"
        )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if isinstance(args.output_dir, str) and args.output_dir
        else input_npz_path.with_suffix("")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames_2d = [_frame_to_2d(rollout[t]) for t in range(rollout.shape[0])]
    vmin = min(float(frame.min()) for frame in frames_2d)
    vmax = max(float(frame.max()) for frame in frames_2d)
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6

    rendered_png_bytes: list[bytes] = []
    for t, frame_2d in enumerate(frames_2d):
        png_bytes = _render_frame_png(
            frame_2d,
            vmin=vmin,
            vmax=vmax,
            title=f"{args.field} step {t}",
            fig_width=args.fig_width,
            fig_height=args.fig_height,
            dpi=args.dpi,
            cmap=args.cmap,
        )
        png_path = output_dir / f"{args.field}_step_{t:04d}.png"
        png_path.write_bytes(png_bytes)
        rendered_png_bytes.append(png_bytes)

    print(f"[rollout-viz] wrote_png_frames={len(rendered_png_bytes)} output_dir={output_dir}")

    if args.make_gif:
        try:
            import imageio.v2 as imageio  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "imageio is required for GIF output. Install with `pip install imageio`."
            ) from exc
        rendered_images = [np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes]
        gif_path = output_dir / f"{args.field}.gif"
        effective_fps = args.fps * args.speed
        if effective_fps <= 0:
            raise ValueError("--fps * --speed must be > 0")
        imageio.mimsave(gif_path, rendered_images, duration=1.0 / effective_fps)
        print(f"[rollout-viz] wrote_gif={gif_path}")

    if args.make_mp4:
        try:
            import imageio.v2 as imageio  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "imageio is required for MP4 output. Install with `pip install imageio[ffmpeg]`."
            ) from exc
        rendered_images = [np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes]
        mp4_path = output_dir / f"{args.field}.mp4"
        effective_fps = args.fps * args.speed
        if effective_fps <= 0:
            raise ValueError("--fps * --speed must be > 0")
        imageio.mimsave(mp4_path, rendered_images, fps=effective_fps)
        print(f"[rollout-viz] wrote_mp4={mp4_path}")


if __name__ == "__main__":
    main()

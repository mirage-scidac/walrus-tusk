from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from walrus_tusk.core.dump_discovery import _latest_walrus_prediction_dump, _matching_reference_dump
from walrus_tusk.core.rollout_visualization import (
    render_video as _render_video,
    resolve_visualization_field,
    visualization_channel_index,
)


def render_rollout_video(
    *,
    ypred_path: str | Path,
    yref_path: str | Path | None = None,
    output_path: str | Path,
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
    image_output_dir: str | Path | None = None,
) -> Path:
    """Render a comparison video from prediction/reference rollout dumps."""

    resolved_ypred_path = Path(ypred_path).expanduser().resolve()
    resolved_yref_path = (
        Path(yref_path).expanduser().resolve()
        if yref_path is not None
        else _matching_reference_dump(resolved_ypred_path)
    )
    return _render_video(
        ypred_path=resolved_ypred_path,
        yref_path=resolved_yref_path,
        output_path=Path(output_path).expanduser().resolve(),
        sample_index=sample_index,
        channel_index=channel_index,
        start=start,
        stop=stop,
        stride=stride,
        fps=fps,
        speed=speed,
        fig_width=fig_width,
        fig_height=fig_height,
        dpi=dpi,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        error_vmax=error_vmax,
        image_output_dir=(
            Path(image_output_dir).expanduser().resolve()
            if image_output_dir is not None
            else None
        ),
    )


def render_rollout_visuals(
    *,
    output_dir: str | Path,
    manifest: dict[str, Any] | None = None,
    visualization_formats: Iterable[str] = ("mp4",),
    visualization_field: str | None = None,
    default_channel_on_missing_fields: bool = False,
    log: Any | None = None,
) -> list[Path]:
    """Render rollout visualizations from Walrus dump artifacts under an output directory."""

    formats = {str(fmt).lower() for fmt in visualization_formats}
    if not formats:
        if log is not None:
            log("no rollout visualization format requested")
        return []

    resolved_output_dir = Path(output_dir).expanduser().resolve()
    ypred_path = _latest_walrus_prediction_dump(resolved_output_dir)
    if ypred_path is None:
        if log is not None:
            log("Warning: no Walrus ypred_*.npy dumps found under rollout output, visualization skipped")
        return []

    yref_path = _matching_reference_dump(ypred_path)
    visualization_field = resolve_visualization_field(
        manifest=manifest,
        visualization_field=visualization_field,
    )
    channel_index = visualization_channel_index(
        manifest=manifest,
        visualization_field=visualization_field,
        default_channel_on_missing_fields=default_channel_on_missing_fields,
        log=log,
    )
    rendered_paths: list[Path] = []
    for fmt in sorted(formats):
        rendered_path = ypred_path.with_name(
            f"{ypred_path.stem}_{visualization_field}_comparison.{fmt}"
        )
        rendered_paths.append(
            render_rollout_video(
                ypred_path=ypred_path,
                yref_path=yref_path,
                output_path=rendered_path,
                channel_index=channel_index,
            )
        )
        if log is not None:
            log(f"Wrote {fmt.upper()} to {rendered_path}")
    return rendered_paths


@dataclass(frozen=True)
class RolloutVisualization:
    """Reusable renderer bound to a prediction/reference rollout dump pair."""

    ypred_path: Path
    yref_path: Path

    @classmethod
    def from_dumps(
        cls,
        *,
        ypred_path: str | Path,
        yref_path: str | Path | None = None,
    ) -> "RolloutVisualization":
        resolved_ypred_path = Path(ypred_path).expanduser().resolve()
        resolved_yref_path = (
            Path(yref_path).expanduser().resolve()
            if yref_path is not None
            else _matching_reference_dump(resolved_ypred_path)
        )
        return cls(ypred_path=resolved_ypred_path, yref_path=resolved_yref_path)

    def render_video(
        self,
        *,
        output_path: str | Path,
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
        image_output_dir: str | Path | None = None,
    ) -> Path:
        return render_rollout_video(
            ypred_path=self.ypred_path,
            yref_path=self.yref_path,
            output_path=output_path,
            sample_index=sample_index,
            channel_index=channel_index,
            start=start,
            stop=stop,
            stride=stride,
            fps=fps,
            speed=speed,
            fig_width=fig_width,
            fig_height=fig_height,
            dpi=dpi,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            error_vmax=error_vmax,
            image_output_dir=image_output_dir,
        )

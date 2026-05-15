from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from walrus_tusk.cli.run_finetune import run_finetune
from walrus_tusk.cli.run_rollout import run_rollout
from walrus_tusk.phase_field.cli.render_phase_field_video import (
    _matching_reference_dump,
    render_video,
)
from walrus_tusk.phase_field.cli.visualize_phase_field_rollout import (
    _load_yaml,
    _frame_to_2d,
    _render_frame_png,
)


def _log(message: str, phase: str = "pipeline") -> None:
    print(f"[{phase}] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Run complete phase-field pipeline: finetune → rollout → visualize"
    )
    parser.add_argument("--config", required=True, help="Single walrus-tusk experiment YAML")
    return parser


def _pipeline_config(config_path: Path) -> dict[str, Any]:
    cfg = _load_yaml(config_path)
    pipeline_cfg = cfg.get("pipeline", {})
    if pipeline_cfg is None:
        return {}
    if not isinstance(pipeline_cfg, dict):
        raise ValueError("Config field 'pipeline' must be a mapping")
    return pipeline_cfg


def _rollout_visualization_formats(pipeline_cfg: dict[str, Any]) -> set[str]:
    raw_format = pipeline_cfg.get("rollout_visualization_format")
    if raw_format is not None:
        if not isinstance(raw_format, str):
            raise ValueError("pipeline.rollout_visualization_format must be one of: none, gif, mp4, both")
        selected = raw_format.strip().lower()
        if selected in {"", "none", "false", "off"}:
            return set()
        if selected == "both":
            return {"gif", "mp4"}
        if selected in {"gif", "mp4"}:
            return {selected}
        raise ValueError("pipeline.rollout_visualization_format must be one of: none, gif, mp4, both")

    formats: set[str] = set()
    if bool(pipeline_cfg.get("make_gif_after_train", False)):
        formats.add("gif")
    if bool(pipeline_cfg.get("make_mp4_after_train", False)):
        formats.add("mp4")
    return formats


def _run_post_train_rollout(pipeline_cfg: dict[str, Any]) -> bool:
    if "run_post_train_rollout" in pipeline_cfg:
        return bool(pipeline_cfg["run_post_train_rollout"])
    return bool(pipeline_cfg.get("run_rollout_after_train", True))


def _latest_walrus_prediction_dump(rollout_output_dir: Path) -> Path | None:
    candidates = sorted(
        rollout_output_dir.glob("viz/**/full_trajectory_dumps/ypred_*.npy"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _finetune_visualization_source(finetune_result: dict[str, Any]) -> dict[str, Any]:
    manifest_path_raw = finetune_result.get("manifest_path")
    if not isinstance(manifest_path_raw, str) or not manifest_path_raw:
        return {}

    manifest_path = Path(manifest_path_raw).expanduser().resolve()
    try:
        manifest = _load_yaml(manifest_path)
    except Exception as exc:
        _log(f"Warning: could not read manifest for training visualizations: {exc}", "pipeline")
        return {}

    experiment_dir = manifest.get("experiment_dir")
    if not isinstance(experiment_dir, str) or not experiment_dir:
        return {}
    return {"output_dir": experiment_dir}


def _render_walrus_dump_visualizations(
    *,
    rollout_result: dict[str, Any],
    visualization_formats: set[str],
    visualization_field: str,
) -> bool:
    output_dir_raw = rollout_result.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        _log("Warning: rollout output directory missing, visualization skipped", "pipeline")
        return False

    output_dir = Path(output_dir_raw).expanduser().resolve()
    ypred_path = _latest_walrus_prediction_dump(output_dir)
    if ypred_path is None:
        _log(
            "Warning: no Walrus ypred_*.npy dumps found under rollout output, "
            "visualization skipped",
            "pipeline",
        )
        return False

    yref_path = _matching_reference_dump(ypred_path)
    rendered_any = False
    for fmt in sorted(visualization_formats):
        rendered_path = ypred_path.with_name(
            f"{ypred_path.stem}_{visualization_field}_comparison.{fmt}"
        )
        render_video(
            ypred_path=ypred_path,
            yref_path=yref_path,
            output_path=rendered_path,
        )
        _log(f"Wrote {fmt.upper()} to {rendered_path}", "pipeline")
        rendered_any = True
    return rendered_any


def run_finetune_rollout_visualize(
    *,
    config_path: Path,
) -> dict[str, Any]:
    """Run complete pipeline: finetune → rollout → visualize."""
    pipeline_cfg = _pipeline_config(config_path)
    dry_run = bool(pipeline_cfg.get("dry_run", False))
    run_post_train_rollout = _run_post_train_rollout(pipeline_cfg)
    generate_rollout_visuals_after_train = bool(
        pipeline_cfg.get("generate_rollout_visuals_after_train", True)
    )
    visualization_field = str(pipeline_cfg.get("visualization_field", "damage"))
    visualization_formats = _rollout_visualization_formats(pipeline_cfg)
    
    # ==================== STEP 1: FINETUNE ====================
    _log("Starting fine-tuning phase", "pipeline")
    finetune_result = run_finetune(
        config_path=config_path,
        dry_run=dry_run,
    )
    _log(f"Fine-tuning complete", "pipeline")
    _log(f"  Checkpoint: {finetune_result.get('checkpoint_path')}", "pipeline")
    _log(f"  Manifest: {finetune_result.get('manifest_path')}", "pipeline")
    
    if dry_run:
        _log("Skipping rollout and visualization", "pipeline")
        return finetune_result

    rollout_result: dict[str, Any] = {}
    visualization_source_result: dict[str, Any] = {}
    if run_post_train_rollout:
        # ==================== STEP 2: ROLLOUT ====================
        _log("Starting rollout/validation phase", "pipeline")
        rollout_result = run_rollout(
            config_path=config_path,
            checkpoint_path_override=finetune_result.get("checkpoint_path"),
            manifest_path_override=finetune_result.get("manifest_path"),
        )
        visualization_source_result = rollout_result
        _log("Rollout complete", "pipeline")
        _log(f"  Output directory: {rollout_result.get('output_dir')}", "pipeline")
    else:
        visualization_source_result = _finetune_visualization_source(finetune_result)
        _log("Skipping separate rollout phase; using training rollout dumps", "pipeline")
    
    if not generate_rollout_visuals_after_train:
        _log("Skipping visualization step", "pipeline")
        return {**finetune_result, **rollout_result}
    
    # ==================== STEP 3: VISUALIZATION ====================
    _log("Starting visualization phase", "pipeline")
    
    # Resolve the NPZ path from the config
    try:
        cfg = _load_yaml(config_path)
        inference_cfg = cfg.get("inference", {})
        output_npz = inference_cfg.get("output_npz")
        if not output_npz:
            if not visualization_formats:
                _log("No rollout visualization format requested", "pipeline")
                return {**finetune_result, **rollout_result}
            if _render_walrus_dump_visualizations(
                rollout_result=visualization_source_result,
                visualization_formats=visualization_formats,
                visualization_field=visualization_field,
            ):
                _log("Visualization complete", "pipeline")
            else:
                _log(
                    "Warning: 'inference.output_npz' not set and no Walrus dumps "
                    "were rendered, visualization skipped",
                    "pipeline",
                )
            return {**finetune_result, **rollout_result}
        
        input_npz_path = Path(output_npz).expanduser().resolve()
        if not input_npz_path.exists():
            _log(f"Warning: Rollout NPZ not found at {input_npz_path}, visualization skipped", "pipeline")
            return {**finetune_result, **rollout_result}
        
        with np.load(input_npz_path) as payload:
            if visualization_field not in payload:
                _log(
                    f"Warning: Field '{visualization_field}' not found in rollout NPZ. "
                    f"Available keys: {list(payload.keys())}",
                    "pipeline"
                )
                return {**finetune_result, **rollout_result}
            
            rollout = np.asarray(payload[visualization_field])
        
        if rollout.ndim < 3:
            _log(
                f"Warning: Expected rollout field to include time and spatial dimensions, got shape {rollout.shape}",
                "pipeline"
            )
            return {**finetune_result, **rollout_result}
        
        # Create output directory for visualizations
        viz_output_dir = input_npz_path.with_suffix("")
        viz_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Render PNG frames
        frames_2d = [_frame_to_2d(rollout[t]) for t in range(rollout.shape[0])]
        vmin = min(float(frame.min()) for frame in frames_2d)
        vmax = max(float(frame.max()) for frame in frames_2d)
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        
        rendered_png_bytes = []
        for t, frame_2d in enumerate(frames_2d):
            png_bytes = _render_frame_png(
                frame_2d,
                vmin=vmin,
                vmax=vmax,
                title=f"{visualization_field} step {t}",
            )
            png_path = viz_output_dir / f"{visualization_field}_step_{t:04d}.png"
            png_path.write_bytes(png_bytes)
            rendered_png_bytes.append(png_bytes)
        
        _log(f"Wrote {len(rendered_png_bytes)} PNG frames to {viz_output_dir}", "pipeline")
        
        # Create GIF if requested
        if "gif" in visualization_formats:
            try:
                import imageio.v2 as imageio  # type: ignore
            except ModuleNotFoundError as exc:
                _log(f"Warning: imageio not available for GIF creation: {exc}", "pipeline")
            else:
                from io import BytesIO
                rendered_images = [
                    np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes
                ]
                gif_path = viz_output_dir / f"{visualization_field}.gif"
                imageio.mimsave(gif_path, rendered_images, duration=0.35)
                _log(f"Wrote GIF to {gif_path}", "pipeline")
        
        # Create MP4 if requested
        if "mp4" in visualization_formats:
            try:
                import imageio.v2 as imageio  # type: ignore
            except ModuleNotFoundError as exc:
                _log(f"Warning: imageio not available for MP4 creation: {exc}", "pipeline")
            else:
                from io import BytesIO
                rendered_images = [
                    np.asarray(imageio.imread(BytesIO(blob))) for blob in rendered_png_bytes
                ]
                mp4_path = viz_output_dir / f"{visualization_field}.mp4"
                imageio.mimsave(mp4_path, rendered_images, fps=3)
                _log(f"Wrote MP4 to {mp4_path}", "pipeline")
        
        _log("Visualization complete", "pipeline")
        
    except Exception as e:
        _log(f"Warning: Visualization failed: {e}", "pipeline")
    
    return {**finetune_result, **rollout_result}


def main() -> None:
    args = build_parser().parse_args()
    result = run_finetune_rollout_visualize(
        config_path=Path(args.config),
    )
    
    print("\n" + "=" * 60)
    print("COMPLETE PIPELINE RESULTS")
    print("=" * 60)
    for key in (
        "checkpoint_path",
        "manifest_path",
        "effective_config_path",
        "output_dir",
        "max_rollout_steps",
    ):
        if key in result:
            print(f"{key}: {result[key]}")
    print("=" * 60)


if __name__ == "__main__":
    main()

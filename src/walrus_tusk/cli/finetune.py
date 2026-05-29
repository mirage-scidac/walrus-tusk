from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
from typing import Any

from walrus_tusk.core.rendering import render_walrus_config
from walrus_tusk.core.config import _load_yaml
from walrus_tusk.core.dump_discovery import _latest_walrus_prediction_dump, _matching_reference_dump
from walrus_tusk.core.rollout_visualization import (
    render_rollout_npz_visualizations,
    render_video,
    rollout_visualization_formats,
    run_post_train_rollout_enabled,
)
from walrus_tusk.core.training_adapter import (
    run_walrus_dry_run,
    run_walrus_training,
)
from walrus_tusk.cli.run_rollout import run_rollout


def _log(message: str) -> None:
    print(f"[finetune] {message}", flush=True)


def _pipeline_config(experiment_cfg: dict[str, Any]) -> dict[str, Any]:
    pipeline_cfg = experiment_cfg.get("pipeline", {})
    if pipeline_cfg is None:
        return {}
    if not isinstance(pipeline_cfg, dict):
        raise ValueError("Config field 'pipeline' must be a mapping")
    return pipeline_cfg


def _finetune_visualization_source(finetune_result: dict[str, Any]) -> dict[str, Any]:
    manifest_path_raw = finetune_result.get("manifest_path")
    if not isinstance(manifest_path_raw, str) or not manifest_path_raw:
        return {}

    manifest_path = Path(manifest_path_raw).expanduser().resolve()
    try:
        manifest = _load_yaml(manifest_path)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        _log(f"Warning: could not read manifest for training visualizations: {exc}")
        return {}

    experiment_dir = manifest.get("experiment_dir")
    if not isinstance(experiment_dir, str) or not experiment_dir:
        return {}
    return {
        "manifest_path": str(manifest_path),
        "output_dir": experiment_dir,
    }


def _visualization_channel_index(
    *,
    rollout_result: dict[str, Any],
    visualization_field: str,
) -> int:
    manifest_path_raw = rollout_result.get("manifest_path")
    if not isinstance(manifest_path_raw, str) or not manifest_path_raw:
        _log(
            "Warning: rollout manifest path missing; defaulting visualization to channel 0"
        )
        return 0

    manifest_path = Path(manifest_path_raw).expanduser().resolve()
    manifest = _load_yaml(manifest_path)
    variable_field_names = _resolve_dump_field_names(manifest)
    if not isinstance(variable_field_names, list) or not all(
        isinstance(name, str) for name in variable_field_names
    ):
        raise ValueError(
            "Manifest or converted dataset must include field names to map "
            "pipeline.visualization_field to a rollout channel."
        )
    if visualization_field not in variable_field_names:
        raise ValueError(
            f"Field {visualization_field!r} is not in manifest variable_field_names: "
            f"{variable_field_names}"
        )
    return variable_field_names.index(visualization_field)


def _decode_hdf5_attr_string(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _field_names_from_converted_dataset(manifest: dict[str, Any]) -> list[str] | None:
    converted_root_raw = manifest.get("converted_root")
    if not isinstance(converted_root_raw, str) or not converted_root_raw:
        return None

    converted_root = Path(converted_root_raw).expanduser().resolve()
    candidates: list[Path] = []
    for split in ("valid", "test", "train"):
        candidates.extend(sorted((converted_root / "data" / split).glob("*.hdf5")))
    if not candidates:
        return None

    try:
        h5py = import_module("h5py")
    except ModuleNotFoundError:
        return None

    variable_names = manifest.get("variable_field_names")
    if not isinstance(variable_names, list):
        return None
    variable_name_set = {str(name) for name in variable_names}

    with h5py.File(candidates[0], "r") as handle:
        raw_field_names = handle["t0_fields"].attrs.get("field_names")
        if raw_field_names is None:
            return None
        field_names = [_decode_hdf5_attr_string(name) for name in raw_field_names]

    return [name for name in field_names if name in variable_name_set]


def _resolve_dump_field_names(manifest: dict[str, Any]) -> list[str] | None:
    field_names = _field_names_from_converted_dataset(manifest)
    if field_names:
        return field_names
    variable_field_names = manifest.get("variable_field_names")
    if isinstance(variable_field_names, list):
        return [str(name) for name in variable_field_names]
    return None


def _render_walrus_dump_visualizations(
    *,
    rollout_result: dict[str, Any],
    visualization_formats: set[str],
    visualization_field: str,
) -> bool:
    output_dir_raw = rollout_result.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        _log("Warning: rollout output directory missing, visualization skipped")
        return False

    output_dir = Path(output_dir_raw).expanduser().resolve()
    ypred_path = _latest_walrus_prediction_dump(output_dir)
    if ypred_path is None:
        _log(
            "Warning: no Walrus ypred_*.npy dumps found under rollout output, visualization skipped"
        )
        return False

    yref_path = _matching_reference_dump(ypred_path)
    channel_index = _visualization_channel_index(
        rollout_result=rollout_result,
        visualization_field=visualization_field,
    )
    rendered_any = False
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
        _log(f"Wrote {fmt.upper()} to {rendered_path}")
        rendered_any = True
    return rendered_any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Run Walrus fine-tuning")
    parser.add_argument("--config", required=True, help="Single walrus-tusk experiment YAML")
    parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_finetune(
    *,
    config_path: Path,
    distribution: str | None = None,
    max_train_steps: int | None = None,
    dry_run: bool = False,
) -> dict:
    rendered = render_walrus_config(
        config_path=config_path,
        distribution=distribution,
        max_train_steps=max_train_steps,
    )
    resolved = rendered.resolved
    _log(f"loaded user config: {resolved.user_config_path}")
    _log(f"using base config: {resolved.base_config_path}")
    if dry_run:
        _log("validated config without instantiating the model")
        return run_walrus_dry_run(
            resolved=resolved,
            walrus_cfg=rendered.walrus_cfg,
            adapter_metadata=rendered.adapter_metadata,
        )

    pipeline_cfg = _pipeline_config(resolved.experiment_cfg)
    run_post_train_rollout = run_post_train_rollout_enabled(pipeline_cfg)
    generate_rollout_visuals_after_train = bool(
        pipeline_cfg.get("generate_rollout_visuals_after_train", True)
    )
    visualization_field = str(pipeline_cfg.get("visualization_field", "damage"))
    visualization_formats = rollout_visualization_formats(pipeline_cfg)

    _log("handing off to Walrus Trainer")
    finetune_result = run_walrus_training(
        resolved=resolved,
        walrus_cfg=rendered.walrus_cfg,
        adapter_metadata=rendered.adapter_metadata,
        old_field_index_map=rendered.old_field_index_map,
    )

    rollout_result: dict[str, Any] = {}
    visualization_source_result: dict[str, Any] = {}
    if run_post_train_rollout:
        _log("starting post-train rollout/validation phase")
        rollout_result = run_rollout(
            config_path=config_path,
            checkpoint_path_override=finetune_result.get("checkpoint_path"),
            manifest_path_override=finetune_result.get("manifest_path"),
        )
        visualization_source_result = rollout_result
        _log("post-train rollout complete")
    else:
        visualization_source_result = _finetune_visualization_source(finetune_result)

    if not generate_rollout_visuals_after_train:
        _log("skipping visualization step")
        return {**finetune_result, **rollout_result}

    _log("starting post-train visualization phase")
    try:
        inference_cfg = resolved.experiment_cfg.get("inference", {})
        if not isinstance(inference_cfg, dict):
            inference_cfg = {}
        output_npz = inference_cfg.get("output_npz")
        if not output_npz:
            if not visualization_formats:
                _log("no rollout visualization format requested")
                return {**finetune_result, **rollout_result}
            if _render_walrus_dump_visualizations(
                rollout_result=visualization_source_result,
                visualization_formats=visualization_formats,
                visualization_field=visualization_field,
            ):
                _log("visualization complete")
            else:
                _log(
                    "Warning: 'inference.output_npz' not set and no Walrus dumps were rendered, visualization skipped"
                )
            return {**finetune_result, **rollout_result}

        input_npz_path = Path(str(output_npz)).expanduser().resolve()
        if not input_npz_path.exists():
            _log(f"Warning: rollout NPZ not found at {input_npz_path}, visualization skipped")
            return {**finetune_result, **rollout_result}

        viz_output_dir = input_npz_path.with_suffix("")
        viz_report = render_rollout_npz_visualizations(
            input_npz_path=input_npz_path,
            field_name=visualization_field,
            output_dir=viz_output_dir,
            formats=visualization_formats,
        )
        _log(
            f"wrote {viz_report.get('png_count')} PNG frames to {viz_report.get('output_dir')}"
        )
        if "gif_path" in viz_report:
            _log(f"Wrote GIF to {viz_report['gif_path']}")
        if "mp4_path" in viz_report:
            _log(f"Wrote MP4 to {viz_report['mp4_path']}")
        _log("visualization complete")
    except (FileNotFoundError, OSError, RuntimeError, ValueError, IndexError) as exc:
        _log(f"Warning: visualization failed: {exc}")

    return {**finetune_result, **rollout_result}


def main() -> None:
    args = build_parser().parse_args()
    result = run_finetune(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        dry_run=args.dry_run,
    )
    print("Fine-tuning complete")
    for key in ("checkpoint_path", "manifest_path", "effective_config_path", "restart_config_path", "report_path"):
        print(f"{key}: {result.get(key)}")


if __name__ == "__main__":
    main()

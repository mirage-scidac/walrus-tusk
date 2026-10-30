from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from omegaconf import DictConfig, OmegaConf
from walrus_tusk import render_rollout_video
from walrus_tusk.cli.add_latent_column import run_add_latent_column
from walrus_tusk.cli.finetune import run_finetune
from walrus_tusk.cli.inspect_latents import inspect_latents
from walrus_tusk.cli.plot_latent_projection import run_plot_latent_projection
from walrus_tusk.cli.plot_latent_teacher_drift import (
    _parse_labels,
    run_plot_latent_teacher_drift,
)
from walrus_tusk.cli.plot_latent_velocity import run_plot_latent_velocity
from walrus_tusk.cli.plot_rollout_fields import run_plot_rollout_fields
from walrus_tusk.cli.probe_latent_decodability import run_probe_latent_decodability
from walrus_tusk.cli.render_config import render_config
from walrus_tusk.cli.run_rollout import _log, _visualization_config
from walrus_tusk.core.artifacts import find_manifest
from walrus_tusk.core.clean_rollout import clean_rollout
from walrus_tusk.core.dump_discovery import _latest_prediction_dump, _matching_reference_dump
from walrus_tusk.core.latent_extraction import extract_latents
from walrus_tusk.core.predictor import export_model_bundle
from walrus_tusk.core.rollout_runner import _resolve_rollout_paths, rollout
from walrus_tusk.core.rollout_visualization import _load_yaml, visualization_channel_index
from walrus_tusk.core.sweeps import build_sweep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("walrus-tusk")
    subparsers = parser.add_subparsers(dest="command", required=True)

    render_config_parser = subparsers.add_parser("render-config", help="Render Walrus YAML from an experiment config")
    render_config_parser.add_argument("--config", required=True)
    render_config_parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    render_config_parser.add_argument("--max-train-steps", type=int, default=None)
    render_config_parser.add_argument("--output", default=None)
    render_config_parser.set_defaults(handler=_handle_render_config)

    finetune_parser = subparsers.add_parser("finetune", help="Run Walrus fine-tuning")
    finetune_parser.add_argument("--config", required=True)
    finetune_parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    finetune_parser.add_argument("--max-train-steps", type=int, default=None)
    finetune_parser.add_argument("--dry-run", action="store_true")
    finetune_parser.set_defaults(handler=_handle_finetune)

    rollout_parser = subparsers.add_parser("rollout", help="Run validation-style rollout")
    rollout_parser.add_argument("--checkpoint-path", required=True)
    rollout_parser.add_argument("--dataset-path", required=True)
    rollout_parser.add_argument("--manifest-path", "--training-manifest-path", dest="manifest_path", default=None)
    rollout_parser.add_argument("--effective-config-path", default=None)
    rollout_parser.add_argument("--output-dir", default=None)
    rollout_parser.add_argument("--dataset-id", default=None)
    rollout_parser.add_argument("--well-base-path", default=None)
    rollout_parser.add_argument("--max-rollout-steps", type=int, default=None)
    rollout_parser.add_argument("--generate-rollout-visuals", action="store_true")
    rollout_parser.add_argument("--rollout-visualization-format", choices=["none", "gif", "mp4", "both"], default=None)
    rollout_parser.add_argument("--visualization-field", default=None)
    rollout_parser.set_defaults(handler=_handle_rollout)

    clean_rollout_parser = subparsers.add_parser(
        "clean_rollout",
        help="Run direct checkpoint inference without the Walrus train loop",
    )
    clean_rollout_parser.add_argument(
        "--checkpoint-path", "--checkpoint_path", dest="checkpoint_path", required=True
    )
    clean_rollout_parser.add_argument(
        "--effective-config-path",
        "--effective_config_path",
        dest="effective_config_path",
        required=True,
        help="Path to the training run's generated effective_config.yaml",
    )
    clean_rollout_parser.add_argument(
        "--dataset-path", "--dataset_path", dest="dataset_path", required=True
    )
    clean_rollout_parser.add_argument(
        "--num-rollout-steps",
        "--num_rollout_steps",
        dest="num_rollout_steps",
        type=int,
        default=100,
    )
    clean_rollout_parser.add_argument(
        "--input-steps", "--input_steps", dest="input_steps", type=int, default=None
    )
    clean_rollout_parser.add_argument(
        "--output-path", "--output_path", dest="output_path", default=None
    )
    clean_rollout_parser.add_argument("--device", default="auto")
    clean_rollout_parser.add_argument(
        "--layout-path", "--layout_path", dest="layout_path", default=None
    )
    clean_rollout_parser.add_argument(
        "--visualization-field",
        "--visualization_field",
        dest="visualization_field",
        default="damage",
    )
    clean_rollout_parser.set_defaults(handler=_handle_clean_rollout)

    latents_parser = subparsers.add_parser(
        "extract-latents",
        help="Extract pooled processor latents from validation trajectories",
    )
    latents_parser.add_argument(
        "--checkpoint-path", "--checkpoint_path", dest="checkpoint_path", required=True
    )
    latents_parser.add_argument(
        "--effective-config-path",
        "--effective_config_path",
        dest="effective_config_path",
        required=True,
    )
    latents_parser.add_argument(
        "--dataset-path", "--dataset_path", dest="dataset_path", required=True
    )
    latents_parser.add_argument(
        "--output-path", "--output_path", dest="output_path", required=True
    )
    latents_parser.add_argument("--config-id", "--config_id", dest="config_id", default=None)
    latents_parser.add_argument(
        "--num-rollout-steps",
        "--num_rollout_steps",
        dest="num_rollout_steps",
        type=int,
        default=None,
        help="Optional cap on future timesteps per trajectory; omitted means all available steps.",
    )
    latents_parser.add_argument(
        "--input-steps", "--input_steps", dest="input_steps", type=int, default=None
    )
    latents_parser.add_argument("--device", default="auto")
    latents_parser.add_argument(
        "--layout-path", "--layout_path", dest="layout_path", default=None
    )
    latents_parser.add_argument(
        "--max-trajectories",
        "--max_trajectories",
        dest="max_trajectories",
        type=int,
        default=None,
    )
    latents_parser.add_argument(
        "--custom-metric",
        "--custom_metric",
        dest="custom_metrics",
        action="append",
        default=None,
        help=(
            "Python callable loaded as /path/to/file.py:function_name. The callable "
            "receives predicted_fields, reference_fields, sample, steps, and "
            "trajectory_path, and returns {column_name: per_timestep_values}. "
            "Can be repeated."
        ),
    )
    latents_parser.add_argument(
        "--exclude-teacher-forced",
        "--exclude_teacher_forced",
        dest="exclude_teacher_forced",
        action="store_true",
        help=(
            "Skip one-step embeddings from ground-truth context windows. "
            "By default extraction includes teacher_forced rows plus "
            "paired_latent_l2 and latent_l2_to_teacher distance columns."
        ),
    )
    latents_parser.add_argument(
        "--save-every-trajectories",
        "--save_every_trajectories",
        dest="save_every_trajectories",
        type=int,
        default=5,
        help=(
            "Write a resumable partial .npz after this many completed trajectories. "
            "Defaults to 5."
        ),
    )
    latents_parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Overwrite --output-path instead of resuming an existing partial file.",
    )
    latents_parser.set_defaults(resume=True)
    latents_parser.set_defaults(handler=_handle_extract_latents)

    inspect_latents_parser = subparsers.add_parser(
        "inspect-latents",
        help="List plottable columns in a latent embeddings .npz file",
    )
    inspect_latents_parser.add_argument("embedding_file")
    inspect_latents_parser.set_defaults(handler=_handle_inspect_latents)

    add_latent_column_parser = subparsers.add_parser(
        "add-latent-column",
        help="Merge a custom per-timestep loss/metric CSV column into a latent .npz file",
    )
    add_latent_column_parser.add_argument("--input", required=True, help="Input .npz from extract-latents")
    add_latent_column_parser.add_argument("--csv", required=True, help="CSV with trajectory_id, timestep, and value columns")
    add_latent_column_parser.add_argument("--output", required=True, help="Output .npz path")
    add_latent_column_parser.add_argument("--value-column", required=True, help="Numeric CSV column to merge")
    add_latent_column_parser.add_argument("--output-column", default=None, help="Column name to write; defaults to --value-column")
    add_latent_column_parser.add_argument("--trajectory-column", default="trajectory_id")
    add_latent_column_parser.add_argument("--timestep-column", default="timestep")
    add_latent_column_parser.add_argument("--missing", choices=["nan", "error"], default="nan")
    add_latent_column_parser.set_defaults(handler=_handle_add_latent_column)

    video_parser = subparsers.add_parser("render-rollout-video", help="Render a rollout comparison video from dumps")
    video_parser.add_argument("--ypred-path", default=None)
    video_parser.add_argument("--yref-path", default=None)
    video_parser.add_argument("--dump-dir", default=None)
    video_parser.add_argument("--manifest-path", "--training-manifest-path", dest="manifest_path", default=None)
    video_parser.add_argument("--output", required=True)
    video_parser.add_argument("--sample-index", type=int, default=0)
    video_parser.add_argument("--channel-index", type=int, default=0)
    video_parser.add_argument("--visualization-field", default=None)
    video_parser.add_argument("--image-output-dir", default=None)
    video_parser.add_argument("--start", type=int, default=0)
    video_parser.add_argument("--stop", type=int, default=None)
    video_parser.add_argument("--stride", type=int, default=1)
    video_parser.add_argument("--fps", type=float, default=3.0)
    video_parser.add_argument("--speed", type=float, default=1.0)
    video_parser.set_defaults(handler=_handle_render_rollout_video)

    export_parser = subparsers.add_parser("export-model", help="Export a portable model bundle")
    export_parser.add_argument("--checkpoint-path", required=True)
    export_parser.add_argument("--manifest-path", required=True)
    export_parser.add_argument("--output-dir", required=True)
    export_parser.add_argument("--no-copy-checkpoint", action="store_true")
    export_parser.set_defaults(handler=_handle_export_model)

    sweep_parser = subparsers.add_parser("make-sweep", help="Generate concrete configs for a sweep")
    sweep_parser.add_argument("--base-config", required=True)
    sweep_parser.add_argument("--sweep-config", required=True)
    sweep_parser.add_argument("--output-dir", required=True)
    sweep_parser.add_argument("--working-dir", default=None)
    sweep_parser.set_defaults(handler=_handle_make_sweep)

    plot_parser = subparsers.add_parser("plot-rollout-fields", help="Plot rollout field comparisons")
    plot_parser.add_argument("--dump-dir", required=True)
    plot_parser.add_argument("--split", default="test", choices=["valid", "test"])
    plot_parser.add_argument("--epoch", type=int, default=None)
    plot_parser.add_argument("--max-samples", type=int, default=10)
    plot_parser.add_argument("--channel-index", type=int, default=0)
    plot_parser.add_argument("--output-pdf", default=None)
    plot_parser.set_defaults(handler=_handle_plot_rollout_fields)

    latent_plot_parser = subparsers.add_parser(
        "plot-latent-projection",
        help="Plot PCA/UMAP projections from latent embedding .npz files",
    )
    latent_plot_parser.add_argument(
        "embedding_files",
        nargs="+",
        help="One or more .npz files produced by extract-latents",
    )
    latent_plot_parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where projection figures are written",
    )
    latent_plot_parser.add_argument(
        "--physical-column",
        default=None,
        help=(
            "Numeric column used for physical-color plots, e.g. damage_mae, "
            "damage_rmse, damage_max, g_c_mean. Use `walrus-tusk inspect-latents "
            "<file.npz>` to list columns. If omitted, a default available physical "
            "column is selected."
        ),
    )
    latent_plot_parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        help="Output format, e.g. pdf or png. Can be repeated. Defaults to pdf.",
    )
    latent_plot_parser.add_argument(
        "--no-umap",
        action="store_true",
        help="Only render PCA plots; by default UMAP is rendered when umap-learn is installed.",
    )
    latent_plot_parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for UMAP when rendered",
    )
    latent_plot_parser.add_argument(
        "--embedding-kind",
        choices=["all", "autoregressive", "teacher_forced"],
        default="autoregressive",
        help=(
            "Rows to plot in trajectory, timestep, and physical-color plots. "
            "Default autoregressive plots rollout-context rows. The separate "
            "embedding-kind plot still shows both row types when present."
        ),
    )
    latent_plot_parser.add_argument(
        "--projection-fit-kind",
        choices=["auto", "all", "autoregressive", "teacher_forced"],
        default="auto",
        help=(
            "Rows used to fit the PCA/UMAP coordinate system before transforming "
            "the plotted rows. auto fits teacher_forced rows when paired "
            "embeddings are present."
        ),
    )
    latent_plot_parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help=(
            "Cutoff for delta_d_max used to split latent points into "
            "pre-crack-init and post-crack-init plots. Defaults to 0.02."
        ),
    )
    latent_plot_parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum number of timesteps to keep from each trajectory before "
            "fitting and plotting projections. If omitted, full trajectories are used."
        ),
    )
    latent_plot_parser.add_argument(
        "--descr",
        default=None,
        help=(
            "Short description appended to manuscript-ready figure filenames, "
            "e.g. a run or dataset label."
        ),
    )
    latent_plot_parser.add_argument(
        "--highlight-trajectory",
        default=None,
        help=(
            "Validation trajectory to draw as a curve on the manuscript PCA/UMAP "
            "figures, e.g. 001. Matches trajectory_id exactly, or by its trailing "
            "number. Dashed before crack init, solid after."
        ),
    )
    latent_plot_parser.set_defaults(handler=_handle_plot_latent_projection)

    probe_parser = subparsers.add_parser(
        "probe-latent-decodability",
        help="Fit simple linear probes from latent embeddings to physical targets",
    )
    probe_parser.add_argument("embedding_files", nargs="+")
    probe_parser.add_argument("--output-csv", default=None, help="Optional CSV path for probe results")
    probe_parser.add_argument(
        "--continuous-target",
        default=None,
        help=(
            "Numeric target column for linear regression, e.g. damage_mae, "
            "damage_max, g_c_mean. Use `walrus-tusk inspect-latents <file.npz>` "
            "to list columns. If omitted, a default available physical column is selected."
        ),
    )
    probe_parser.add_argument(
        "--initiation-column",
        default=None,
        help=(
            "Numeric column used with --initiation-threshold to create a binary "
            "pre/post label, e.g. damage_max or damage_mae."
        ),
    )
    probe_parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column. Both flags are required for binary metrics.",
    )
    probe_parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.25,
        help="Fraction of trajectories held out for testing.",
    )
    probe_parser.add_argument("--random-state", type=int, default=0, help="Random seed for trajectory split")
    probe_parser.set_defaults(handler=_handle_probe_latent_decodability)

    velocity_parser = subparsers.add_parser(
        "plot-latent-velocity",
        help="Plot latent step-to-step displacement over rollout time",
    )
    velocity_parser.add_argument("embedding_files", nargs="+")
    velocity_parser.add_argument("--output", default=None, help="Output image path for the legacy per-config plot, e.g. velocity.png")
    velocity_parser.add_argument("--output-dir", default=None, help="Directory for aggregate/spaghetti velocity figures")
    velocity_parser.add_argument(
        "--max-trajectories",
        type=int,
        default=4,
        help="Maximum number of trajectories plotted per embedding file.",
    )
    velocity_parser.add_argument(
        "--initiation-column",
        default=None,
        help=(
            "Optional numeric column used with --initiation-threshold to draw "
            "vertical pre/post markers, e.g. damage_max or damage_mae."
        ),
    )
    velocity_parser.add_argument(
        "--initiation-threshold",
        type=float,
        default=None,
        help="Threshold for --initiation-column. Both flags are required for markers.",
    )
    velocity_parser.add_argument(
        "--align-to-crack-init",
        action="store_true",
        help="Recenter aggregate/spaghetti plots at the first delta_d_max crossing.",
    )
    velocity_parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help="First delta_d_max >= this value defines crack init for velocity alignment.",
    )
    velocity_parser.add_argument(
        "--spread",
        choices=["std", "minmax"],
        default="std",
        help="Band shown around each aggregate mean curve. Defaults to std.",
    )
    velocity_parser.add_argument("--window-start", type=float, default=20.0)
    velocity_parser.add_argument("--window-end", type=float, default=40.0)
    velocity_parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum trajectory window to keep. With --align-to-crack-init, "
            "this is interpreted as timesteps after crack initiation."
        ),
    )
    velocity_parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        help="Output format for --output-dir figures. Can be repeated. Defaults to pdf.",
    )
    velocity_parser.add_argument(
        "--embedding-kind",
        choices=["all", "autoregressive", "teacher_forced"],
        default="autoregressive",
        help="Rows used to compute latent velocity. Defaults to autoregressive.",
    )
    velocity_parser.set_defaults(handler=_handle_plot_latent_velocity)

    teacher_drift_parser = subparsers.add_parser(
        "plot-latent-teacher-drift",
        help="Plot autoregressive latent drift from teacher-forced state",
    )
    teacher_drift_parser.add_argument("embedding_files", nargs="+")
    teacher_drift_parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where figures are written",
    )
    teacher_drift_parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=0.02,
        help="First delta_d_max greater than this value defines crack init.",
    )
    teacher_drift_parser.add_argument(
        "--normalization",
        choices=["raw", "teacher-norm", "teacher-step"],
        default="teacher-step",
        help=(
            "How to normalize latent_l2_to_teacher. teacher-step divides by "
            "each trajectory's average teacher-forced latent step size."
        ),
    )
    teacher_drift_parser.add_argument(
        "--spread",
        choices=["std", "minmax"],
        default="std",
        help="Band shown around each mean curve. Defaults to std.",
    )
    teacher_drift_parser.add_argument(
        "--time-axis",
        choices=["fraction", "timesteps"],
        default="fraction",
        help=(
            "x-axis for drift plots. fraction rescales each trajectory so 0 is "
            "crack init and 1 is its final (failure) timestep. timesteps uses "
            "timesteps since crack init. Defaults to fraction."
        ),
    )
    teacher_drift_parser.add_argument(
        "--window-start",
        type=float,
        default=None,
        help="Summary window start in --time-axis units. Defaults to 0.5 (fraction) or 20 (timesteps).",
    )
    teacher_drift_parser.add_argument(
        "--window-end",
        type=float,
        default=None,
        help="Summary window end in --time-axis units. Defaults to 1.0 (fraction) or 40 (timesteps).",
    )
    teacher_drift_parser.add_argument(
        "--max-trajectory-length",
        type=int,
        default=None,
        help=(
            "Maximum number of timesteps after crack initiation to keep. "
            "Requires --time-axis timesteps."
        ),
    )
    teacher_drift_parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        help="Output format, e.g. pdf or png. Can be repeated. Defaults to pdf.",
    )
    teacher_drift_parser.add_argument(
        "--no-raw-diagnostic",
        dest="include_raw_diagnostic",
        action="store_false",
        help="Skip the extra raw latent_l2_to_teacher aggregate when normalized.",
    )
    teacher_drift_parser.add_argument(
        "--label",
        dest="labels",
        action="append",
        default=None,
        metavar="CONFIG_ID=LABEL",
        help=(
            "Legend label for a config_id; matplotlib mathtext is supported, e.g. "
            "--label 'my_config=$M_{\\phi \\mathcal{H}}$'. Can be repeated. "
            "Unlabeled configs use their config_id."
        ),
    )
    teacher_drift_parser.set_defaults(
        include_raw_diagnostic=True,
        handler=_handle_plot_latent_teacher_drift,
    )
    return parser


def _handle_render_config(args: argparse.Namespace) -> None:
    result = render_config(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        output=Path(args.output) if args.output is not None else None,
    )
    print("Config render complete")
    for key in ("manifest_path", "effective_config_path", "restart_config_path", "report_path"):
        print(f"{key}: {result.get(key)}")


def _handle_finetune(args: argparse.Namespace) -> None:
    result = run_finetune(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        dry_run=args.dry_run,
    )
    print("Fine-tune orchestration complete")
    for key, value in result.items():
        if key.endswith("_path") or key in {"model_backend", "dry_run"}:
            print(f"{key}: {value}")


def _distributed_env_ready() -> bool:
    return all(name in os.environ for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))


def _saved_rollout_distribution(args: argparse.Namespace) -> tuple[str, int]:
    _checkpoint_dir, _manifest_path, effective_config_path, _output_dir = _resolve_rollout_paths(
        checkpoint_path=args.checkpoint_path,
        manifest_path=args.manifest_path,
        effective_config_path=args.effective_config_path,
        output_dir=args.output_dir,
    )
    walrus_cfg = OmegaConf.load(effective_config_path)
    if not isinstance(walrus_cfg, DictConfig):
        raise ValueError(f"Expected Walrus DictConfig at {effective_config_path}")
    distribution_type = str(walrus_cfg.distribution.distribution_type)
    local_size = int(walrus_cfg.distribution.get("local_size") or 1)
    return distribution_type, local_size


def _maybe_relaunch_rollout_with_torchrun(args: argparse.Namespace) -> None:
    if _distributed_env_ready():
        return
    distribution_type, local_size = _saved_rollout_distribution(args)
    if distribution_type.upper() == "LOCAL":
        return
    if local_size < 2:
        raise ValueError(
            "Saved rollout config requires distributed execution "
            f"({distribution_type.lower()}) but local_size={local_size}. "
            "Relaunch with torchrun after setting a valid distribution.local_size, "
            "or rerender the saved config for local rollout."
        )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={local_size}",
        "-m",
        "walrus_tusk.cli.main",
        *sys.argv[1:],
    ]
    print(
        "[rollout] Saved rollout config uses "
        f"{distribution_type.lower()}; relaunching with torchrun on {local_size} local processes.",
        flush=True,
    )
    os.execv(sys.executable, command)


def _handle_rollout(args: argparse.Namespace) -> None:
    _maybe_relaunch_rollout_with_torchrun(args)
    visualization_formats, resolved_visualization_field = _visualization_config(
        format_override=args.rollout_visualization_format,
        field_override=args.visualization_field,
        generate_visualizations=args.generate_rollout_visuals,
    )
    result = rollout(
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        manifest_path=(
            Path(args.manifest_path).expanduser().resolve()
            if args.manifest_path is not None
            else None
        ),
        effective_config_path=(
            Path(args.effective_config_path).expanduser().resolve()
            if args.effective_config_path is not None
            else None
        ),
        output_dir=Path(args.output_dir).expanduser().resolve() if args.output_dir is not None else None,
        dataset_path=Path(args.dataset_path).expanduser().resolve(),
        dataset_id=args.dataset_id,
        well_base_path=(
            Path(args.well_base_path).expanduser().resolve()
            if args.well_base_path is not None
            else None
        ),
        max_rollout_steps=args.max_rollout_steps,
        generate_visualizations=args.generate_rollout_visuals,
        visualization_formats=visualization_formats,
        visualization_field=resolved_visualization_field,
        log=_log,
    )
    print("Rollout validation complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_clean_rollout(args: argparse.Namespace) -> None:
    result = clean_rollout(
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        effective_config_path=Path(args.effective_config_path).expanduser().resolve(),
        dataset_path=Path(args.dataset_path).expanduser().resolve(),
        num_rollout_steps=args.num_rollout_steps,
        input_steps=args.input_steps,
        output_path=(
            Path(args.output_path).expanduser().resolve()
            if args.output_path is not None
            else None
        ),
        device=args.device,
        layout_path=(
            Path(args.layout_path).expanduser().resolve()
            if args.layout_path is not None
            else None
        ),
        visualization_field=args.visualization_field,
        log=_log,
    )
    print("Clean rollout complete")
    print(f"output_path: {result['output_path']}")
    for output in result["outputs"]:
        print(
            f"sample_{output['sample_number']:04d}: "
            f"{output['ypred_path']} {output['yref_path']} {output['video_path']}"
        )


def _handle_extract_latents(args: argparse.Namespace) -> None:
    result = extract_latents(
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        effective_config_path=Path(args.effective_config_path).expanduser().resolve(),
        dataset_path=Path(args.dataset_path).expanduser().resolve(),
        output_path=Path(args.output_path).expanduser().resolve(),
        config_id=args.config_id,
        num_rollout_steps=args.num_rollout_steps,
        input_steps=args.input_steps,
        device=args.device,
        layout_path=(
            Path(args.layout_path).expanduser().resolve()
            if args.layout_path is not None
            else None
        ),
        max_trajectories=args.max_trajectories,
        custom_metrics=args.custom_metrics,
        include_teacher_forced=not args.exclude_teacher_forced,
        save_every_trajectories=args.save_every_trajectories,
        resume=args.resume,
        log=_log,
    )
    print("Latent extraction complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_inspect_latents(args: argparse.Namespace) -> None:
    result = inspect_latents(
        embedding_file=Path(args.embedding_file).expanduser().resolve(),
    )
    print("Latent embeddings file")
    print(f"path: {result['path']}")
    print(f"config_id: {result['config_id']}")
    print(f"rows: {result['rows']}")
    print(f"embedding_dim: {result['embedding_dim']}")
    print("plottable_columns:")
    for name in result["plottable_columns"]:
        print(f"  - {name}")


def _handle_add_latent_column(args: argparse.Namespace) -> None:
    result = run_add_latent_column(
        input_path=Path(args.input).expanduser().resolve(),
        csv_path=Path(args.csv).expanduser().resolve(),
        output_path=Path(args.output).expanduser().resolve(),
        value_column=args.value_column,
        output_column=args.output_column,
        trajectory_column=args.trajectory_column,
        timestep_column=args.timestep_column,
        missing=args.missing,
    )
    print("Latent column added")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_render_rollout_video(args: argparse.Namespace) -> None:
    if args.ypred_path is None and args.dump_dir is None:
        raise ValueError("render-rollout-video requires --ypred-path or --dump-dir")
    ypred_path = (
        Path(args.ypred_path).expanduser().resolve()
        if args.ypred_path is not None
        else _latest_prediction_dump(Path(args.dump_dir).expanduser().resolve())
    )
    yref_path = (
        Path(args.yref_path).expanduser().resolve()
        if args.yref_path is not None
        else _matching_reference_dump(ypred_path)
    )
    channel_index = args.channel_index
    if args.visualization_field is not None:
        manifest_path = (
            Path(args.manifest_path).expanduser().resolve()
            if args.manifest_path is not None
            else find_manifest(ypred_path)
        )
        if manifest_path is None:
            raise ValueError(
                "render-rollout-video requires --manifest-path or a nearby walrus_tusk_manifest when using --visualization-field"
            )
        manifest = _load_yaml(manifest_path)
        manifest["manifest_path"] = str(manifest_path)
        channel_index = visualization_channel_index(
            manifest=manifest,
            visualization_field=args.visualization_field,
        )
    rendered = render_rollout_video(
        ypred_path=ypred_path,
        yref_path=yref_path,
        output_path=Path(args.output),
        sample_index=args.sample_index,
        channel_index=channel_index,
        start=args.start,
        stop=args.stop,
        stride=args.stride,
        fps=args.fps,
        speed=args.speed,
        image_output_dir=Path(args.image_output_dir) if args.image_output_dir else None,
    )
    print(f"rollout_video_path: {rendered}")
    if args.image_output_dir:
        print(f"rollout_image_dir: {Path(args.image_output_dir)}")


def _handle_export_model(args: argparse.Namespace) -> None:
    bundle = export_model_bundle(
        checkpoint_path=Path(args.checkpoint_path),
        manifest_path=Path(args.manifest_path),
        output_dir=Path(args.output_dir),
        copy_checkpoint=not args.no_copy_checkpoint,
    )
    print("Model bundle exported")
    print(f"bundle_dir: {bundle.root}")
    print(f"checkpoint_path: {bundle.checkpoint_path}")
    print(f"manifest_path: {bundle.manifest_path}")
    print(f"effective_config_path: {bundle.effective_config_path}")


def _handle_make_sweep(args: argparse.Namespace) -> None:
    result = build_sweep(
        base_config_path=Path(args.base_config),
        sweep_config_path=Path(args.sweep_config),
        output_dir=Path(args.output_dir),
        working_dir=Path(args.working_dir) if args.working_dir else None,
    )
    print(f"[sweep] name={result.name}")
    print(f"[sweep] trials={result.trial_count}")
    print(f"[sweep] output_dir={result.output_dir}")
    print(f"[sweep] manifest={result.manifest_path}")
    print(f"[sweep] configs={result.configs_list_path}")
    print(f"[sweep] submit_script={result.submit_script_path}")
    print(f"[sweep] submit with: sbatch {result.submit_script_path}")


def _handle_plot_rollout_fields(args: argparse.Namespace) -> None:
    result = run_plot_rollout_fields(
        dump_dir=Path(args.dump_dir),
        split=args.split,
        epoch=args.epoch,
        max_samples=args.max_samples,
        channel_index=args.channel_index,
        output_pdf=Path(args.output_pdf) if args.output_pdf else None,
    )
    print("Rollout field plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_plot_latent_projection(args: argparse.Namespace) -> None:
    result = run_plot_latent_projection(
        embedding_files=[Path(path).expanduser().resolve() for path in args.embedding_files],
        output_dir=Path(args.output_dir).expanduser().resolve(),
        physical_column=args.physical_column,
        formats=args.formats,
        include_umap=not args.no_umap,
        random_state=args.random_state,
        embedding_kind=args.embedding_kind,
        projection_fit_kind=args.projection_fit_kind,
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        max_trajectory_length=args.max_trajectory_length,
        descr=args.descr,
        highlight_trajectory=args.highlight_trajectory,
    )
    print("Latent projection plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_probe_latent_decodability(args: argparse.Namespace) -> None:
    result = run_probe_latent_decodability(
        embedding_files=[Path(path).expanduser().resolve() for path in args.embedding_files],
        output_csv=(
            Path(args.output_csv).expanduser().resolve()
            if args.output_csv is not None
            else None
        ),
        continuous_target=args.continuous_target,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        test_fraction=args.test_fraction,
        random_state=args.random_state,
    )
    print("Latent decodability probe complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_plot_latent_velocity(args: argparse.Namespace) -> None:
    result = run_plot_latent_velocity(
        embedding_files=[Path(path).expanduser().resolve() for path in args.embedding_files],
        output_path=Path(args.output).expanduser().resolve() if args.output else None,
        output_dir=Path(args.output_dir).expanduser().resolve() if args.output_dir else None,
        max_trajectories=args.max_trajectories,
        initiation_column=args.initiation_column,
        initiation_threshold=args.initiation_threshold,
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        align_to_crack_init=args.align_to_crack_init,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        embedding_kind=args.embedding_kind,
        max_trajectory_length=args.max_trajectory_length,
    )
    print("Latent velocity plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def _handle_plot_latent_teacher_drift(args: argparse.Namespace) -> None:
    result = run_plot_latent_teacher_drift(
        embedding_files=[Path(path).expanduser().resolve() for path in args.embedding_files],
        output_dir=Path(args.output_dir).expanduser().resolve(),
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        normalization=args.normalization,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        formats=args.formats,
        include_raw_diagnostic=args.include_raw_diagnostic,
        max_trajectory_length=args.max_trajectory_length,
        time_axis=args.time_axis,
        labels=_parse_labels(args.labels),
    )
    print("Latent teacher-drift plotting complete")
    for key, value in result.items():
        print(f"{key}: {value}")


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

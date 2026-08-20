from __future__ import annotations

import logging
import json
import os
from pathlib import Path
import shutil
import hashlib
from importlib import import_module
import sys
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict
import torch

from walrus_tusk.core.artifacts import relative_artifact_path
from walrus_tusk.core.config import ResolvedExperimentConfig, write_yaml
from walrus_tusk.core.schema import (
    FieldSchema,
    load_field_schema,
    load_walrus_field_index_map,
    resolve_channel_metadata_from_schema,
)


def _configure_walrus_logging(*, experiment_folder: str, rank: int = 0) -> Path:
    """Attach stdout and file handlers to the Walrus logger from the adapter layer."""
    log_dir = Path(experiment_folder) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"walrus_rank{rank}.log"

    walrus_logger = logging.getLogger("walrus")
    walrus_logger.setLevel(logging.INFO)
    walrus_logger.propagate = False

    for handler in list(walrus_logger.handlers):
        walrus_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    walrus_logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    walrus_logger.addHandler(file_handler)

    walrus_logger.info("Walrus logging initialized from walrus-tusk for rank %s", rank)
    walrus_logger.info("Walrus log file: %s", log_path)
    return log_path


def _resolve_converted_root(experiment_cfg: dict[str, Any]) -> Path:
    dataset_cfg = experiment_cfg.get("dataset", {})
    if not isinstance(dataset_cfg, dict):
        raise ValueError("Config field 'dataset' must be a mapping")
    cache_root = dataset_cfg.get("local_cache_dir")
    dataset_id = dataset_cfg.get("dataset_id")
    if not isinstance(cache_root, str) or not isinstance(dataset_id, str):
        raise ValueError("dataset.local_cache_dir and dataset.dataset_id must be strings")
    return Path(cache_root).expanduser().resolve() / dataset_id


def _load_schema(experiment_cfg: dict[str, Any]) -> FieldSchema:
    dataset_cfg = experiment_cfg.get("dataset", {})
    channel_cfg = dataset_cfg.get("channel_metadata", {}) if isinstance(dataset_cfg, dict) else {}
    schema_path = channel_cfg.get("schema_path") if isinstance(channel_cfg, dict) else None
    if not isinstance(schema_path, str) or not schema_path.strip():
        raise ValueError("dataset.channel_metadata.schema_path must be specified explicitly")
    return load_field_schema(schema_path)


def _ensure_walrus_test_split(converted_root: Path) -> None:
    data_root = converted_root / "data"
    valid_dir = data_root / "valid"
    test_dir = data_root / "test"
    if not valid_dir.exists() or test_dir.exists():
        return
    try:
        test_dir.symlink_to(valid_dir, target_is_directory=True)
    except OSError:
        shutil.copytree(valid_dir, test_dir)


def _old_field_index_map(walrus_cfg: DictConfig) -> dict[str, int]:
    raw = walrus_cfg.get("data", {}).get("field_index_map_override", {})
    out = dict(OmegaConf.to_container(raw, resolve=True)) if OmegaConf.is_config(raw) else dict(raw)
    return out if out else load_walrus_field_index_map()


def _calculate_train_dataset_length(
    *,
    converted_root: Path,
    dataset_id: str,
    schema: FieldSchema,
    training_cfg: dict[str, Any],
) -> int:
    """Return the train split length as Walrus will see it after time-windowing."""

    from walrus.data.multidataset import MixedWellDataset

    batch_size = int(training_cfg.get("batch_size", 1))
    train_dataset = MixedWellDataset(
        well_base_path="",
        well_dataset_info={dataset_id: {"path": str(converted_root)}},
        well_split_name="train",
        use_normalization=False,
        return_grid=True,
        normalize_time_grid=True,
        n_steps_input=int(training_cfg.get("n_steps_input", 6)),
        n_steps_output=int(training_cfg.get("n_steps_output", 1)),
        min_dt_stride=int(training_cfg.get("min_dt_stride", 1)),
        max_dt_stride=int(training_cfg.get("max_dt_stride", 1)),
        restrict_num_trajectories=training_cfg.get("restrict_train_num_trajectories"),
        restrict_num_samples=training_cfg.get("restrict_train_num_samples"),
        restriction_seed=int(training_cfg.get("restriction_seed", 0)),
        prefetch_field_names=False,
        field_index_map_override=dict(schema.field_to_index_map),
        dataset_kws={dataset_id: {"batch_size": batch_size}},
    )
    return int(len(train_dataset))


def _print_max_samples_resolution(
    *,
    dataset_id: str,
    converted_root: Path,
    batch_size: int,
    max_epochs: int | None,
    max_train_steps: int | None,
    train_dataset_length: int | None,
    resolved_max_samples: int,
    max_samples_source: str,
) -> None:
    print("[training-adapter] resolved training data sampling", flush=True)
    print(f"[training-adapter]   dataset_id: {dataset_id}", flush=True)
    print(f"[training-adapter]   converted_root: {converted_root}", flush=True)
    print(f"[training-adapter]   batch_size: {batch_size}", flush=True)
    if train_dataset_length is not None:
        print(
            "[training-adapter]   train_dataset_length: "
            f"{train_dataset_length} Walrus train windows",
            flush=True,
        )
    else:
        print(
            "[training-adapter]   train_dataset_length: not loaded "
            f"({max_samples_source} resolved max_samples)",
            flush=True,
        )
    print(f"[training-adapter]   max_samples_source: {max_samples_source}", flush=True)
    if max_samples_source == "cli_max_train_steps":
        print(
            "[training-adapter]   max_train_steps override: "
            f"{max_train_steps} steps x batch_size {batch_size} = "
            f"max_samples {resolved_max_samples}; trainer max_epoch will be forced to 1",
            flush=True,
        )
    elif max_samples_source == "training.max_training_samples":
        print(
            "[training-adapter]   YAML training.max_training_samples overrides "
            f"auto dataset sizing: {resolved_max_samples}",
            flush=True,
        )
    elif max_samples_source == "auto_train_dataset_length":
        print(
            "[training-adapter]   YAML training.max_training_samples omitted; "
            f"using train_dataset_length as max_samples: {resolved_max_samples}",
            flush=True,
        )
    print(f"[training-adapter]   max_epochs: {max_epochs}", flush=True)
    print(f"[training-adapter]   resolved max_samples: {resolved_max_samples}", flush=True)


def _normalize_optional_positive_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{field_name} must be positive when set")
    return resolved


def _resolve_training_max_samples(training_cfg: dict[str, Any]) -> tuple[int | None, str | None]:
    if training_cfg.get("max_training_samples") is not None:
        return (
            _normalize_optional_positive_int(
                training_cfg.get("max_training_samples"),
                "training.max_training_samples",
            ),
            "training.max_training_samples",
        )
    if training_cfg.get("max_samples") is not None:
        return (
            _normalize_optional_positive_int(
                training_cfg.get("max_samples"),
                "training.max_samples",
            ),
            "training.max_samples",
        )
    return None, None


def _build_data_cfg(
    *,
    experiment_cfg: dict[str, Any],
    schema: FieldSchema,
    converted_root: Path,
    max_train_steps: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset_cfg = experiment_cfg.get("dataset", {})
    training_cfg = experiment_cfg.get("training", {})
    runtime_cfg = experiment_cfg.get("runtime", {})
    if not isinstance(dataset_cfg, dict) or not isinstance(training_cfg, dict):
        raise ValueError("Config fields 'dataset' and 'training' must be mappings")
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}

    channel_cfg = dataset_cfg.get("channel_metadata", {})
    if not isinstance(channel_cfg, dict):
        channel_cfg = {}
    metadata = resolve_channel_metadata_from_schema(
        schema,
        derived_variable_channels=dataset_cfg.get("derived_variable_channels"),
        variable_field_names=channel_cfg.get("variable_field_names"),
        constant_field_names=channel_cfg.get("constant_field_names"),
    )
    dataset_id = dataset_cfg.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("dataset.dataset_id must be a non-empty string")

    batch_size = int(training_cfg.get("batch_size", 1))
    use_normalization = bool(
        training_cfg.get(
            "use_normalization",
            dataset_cfg.get("use_normalization", False),
        )
    )
    max_valid_samples = _normalize_optional_positive_int(
        training_cfg.get("max_valid_samples"),
        "training.max_valid_samples",
    )
    max_test_samples = _normalize_optional_positive_int(
        training_cfg.get("max_test_samples"),
        "training.max_test_samples",
    )
    configured_training_max_samples, configured_training_max_samples_source = _resolve_training_max_samples(
        training_cfg
    )
    resolved_max_samples: int | None = None
    max_samples_source = "walrus_default"
    train_dataset_length: int | None = None
    if max_train_steps is not None:
        resolved_max_samples = batch_size * max_train_steps
        max_samples_source = "cli_max_train_steps"
    elif configured_training_max_samples is not None:
        resolved_max_samples = configured_training_max_samples
        max_samples_source = str(configured_training_max_samples_source)
    else:
        train_dataset_length = _calculate_train_dataset_length(
            converted_root=converted_root,
            dataset_id=dataset_id,
            schema=schema,
            training_cfg=training_cfg,
        )
        if train_dataset_length <= 0:
            raise ValueError(
                "Cannot infer training.max_training_samples because the Walrus train dataset "
                f"under {converted_root} is empty"
            )
        resolved_max_samples = train_dataset_length
        max_samples_source = "auto_train_dataset_length"

    module_parameters: dict[str, Any] = {
        "_target_": "walrus.data.MixedWellDataModule",
        "_convert_": "all",
        "batch_size": batch_size,
        "n_steps_input": int(training_cfg.get("n_steps_input", 6)),
        "n_steps_output": int(training_cfg.get("n_steps_output", 1)),
        "min_dt_stride": int(training_cfg.get("min_dt_stride", 1)),
        "max_dt_stride": int(training_cfg.get("max_dt_stride", 1)),
        "max_rollout_steps": int(training_cfg.get("max_rollout_steps", 60)),
        "use_normalization": use_normalization,
        "prefetch_field_names": False,
        "well_dataset_info": {dataset_id: {"path": str(converted_root)}},
        "dataset_kws": {dataset_id: {"batch_size": batch_size}},
    }
    split_dataset_kws: dict[str, dict[str, dict[str, int]]] = {}
    if max_valid_samples is not None:
        for split_name in ("val", "rollout_val"):
            split_dataset_kws[split_name] = {
                dataset_id: {"restrict_num_samples": max_valid_samples}
            }
    if max_test_samples is not None:
        for split_name in ("test", "rollout_test"):
            split_dataset_kws[split_name] = {
                dataset_id: {"restrict_num_samples": max_test_samples}
            }
    if split_dataset_kws:
        module_parameters["dataset_kws"] = {
            **split_dataset_kws,
            "train": {dataset_id: {"batch_size": batch_size}},
        }
    if resolved_max_samples is not None:
        module_parameters["max_samples"] = resolved_max_samples

    _print_max_samples_resolution(
        dataset_id=dataset_id,
        converted_root=converted_root,
        batch_size=batch_size,
        max_epochs=(
            int(training_cfg["max_epochs"]) if training_cfg.get("max_epochs") is not None else None
        ),
        max_train_steps=max_train_steps,
        train_dataset_length=train_dataset_length,
        resolved_max_samples=resolved_max_samples,
        max_samples_source=max_samples_source,
    )

    data_cfg = {
        "wandb_data_name": dataset_id,
        "well_base_path": "",
        "field_index_map_override": dict(schema.field_to_index_map),
        "module_parameters": module_parameters,
    }
    adapter_metadata = {
        "schema_version": schema.schema_version,
        "schema_path": str(schema.path) if schema.path is not None else None,
        "field_to_index_map": dict(schema.field_to_index_map),
        "variable_field_names": list(metadata["variable_field_names"]),
        "constant_field_names": list(metadata["constant_field_names"]),
        "dataset_id": dataset_id,
        "converted_root": str(converted_root),
        "data_workers": int(runtime_cfg.get("num_workers", 0)),
        "train_dataset_length": train_dataset_length,
        "resolved_max_samples": resolved_max_samples,
        "max_samples_source": max_samples_source,
        "max_valid_samples": max_valid_samples,
        "max_test_samples": max_test_samples,
    }
    return data_cfg, adapter_metadata


def build_walrus_training_config(
    *,
    resolved: ResolvedExperimentConfig,
    distribution: str,
    max_train_steps: int | None,
) -> tuple[DictConfig, dict[str, Any], dict[str, int]]:
    """ Brings together a base walrus cfg, any overrides from the fine-tuning experiment cfg, and the selected schema channel mappings with prescribed fields.
    """
    experiment_cfg = resolved.experiment_cfg
    walrus_cfg = OmegaConf.create(OmegaConf.to_container(resolved.walrus_cfg, resolve=True))
    schema = _load_schema(experiment_cfg)
    converted_root = _resolve_converted_root(experiment_cfg)
    _ensure_walrus_test_split(converted_root)
    data_cfg, metadata = _build_data_cfg(
        experiment_cfg=experiment_cfg,
        schema=schema,
        converted_root=converted_root,
        max_train_steps=max_train_steps,
    )

    training_cfg = experiment_cfg.get("training", {})
    model_cfg = experiment_cfg.get("model", {})
    runtime_cfg = experiment_cfg.get("runtime", {})
    pipeline_cfg = experiment_cfg.get("pipeline", {})
    if not isinstance(training_cfg, dict) or not isinstance(model_cfg, dict):
        raise ValueError("Config fields 'training' and 'model' must be mappings")
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}
    if not isinstance(pipeline_cfg, dict):
        pipeline_cfg = {}

    old_field_map = _old_field_index_map(walrus_cfg)
    source_checkpoint = model_cfg.get("walrus_checkpoint_path")
    source_checkpoint_path = (
        str(Path(source_checkpoint).expanduser().resolve())
        if isinstance(source_checkpoint, str) and source_checkpoint
        else None
    )
    resume_checkpoint = model_cfg.get("resume_checkpoint_path")
    resume_checkpoint_path = (
        str(Path(resume_checkpoint).expanduser().resolve())
        if isinstance(resume_checkpoint, str) and resume_checkpoint
        else None
    )

    with open_dict(walrus_cfg):
        walrus_cfg.data = OmegaConf.create(data_cfg)
        walrus_cfg.data.variable_field_names = list(metadata["variable_field_names"])
        walrus_cfg.data.constant_field_names = list(metadata["constant_field_names"])
        walrus_cfg.data.ordered_field_names = (
            list(metadata["variable_field_names"]) + list(metadata["constant_field_names"])
        )
        walrus_cfg.data_workers = metadata["data_workers"]
        walrus_cfg.automatic_setup = True
        walrus_cfg.auto_resume = bool(model_cfg.get("auto_resume", False))
        walrus_cfg.folder_override = str(resolved.experiment_dir)
        walrus_cfg.checkpoint_override = ""
        walrus_cfg.config_override = ""
        walrus_cfg.validation_mode = False
        walrus_cfg.frozen_components = []
        walrus_cfg.finetune = True
        walrus_cfg.experiment_dir = str(resolved.experiment_dir.parent)
        walrus_cfg.name = str(experiment_cfg.get("experiment", {}).get("name", "walrus_finetune"))
        logger_cfg = {
            "wandb": bool(runtime_cfg.get("wandb", False)),
            "wandb_project_name": str(runtime_cfg.get("wandb_project_name", "walrus")),
        }
        if runtime_cfg.get("wandb_group") is not None:
            logger_cfg["wandb_group"] = str(runtime_cfg["wandb_group"])
        if runtime_cfg.get("wandb_tags") is not None:
            tags = runtime_cfg["wandb_tags"]
            if not isinstance(tags, list):
                raise ValueError("runtime.wandb_tags must be a list")
            logger_cfg["wandb_tags"] = [str(tag) for tag in tags]
        walrus_cfg.logger = OmegaConf.create(logger_cfg)
        walrus_cfg.distribution = OmegaConf.create(
            {
                "distribution_type": distribution,
                "local_size": walrus_cfg.get("distribution", {}).get("local_size", 1),
            }
        )
        walrus_cfg.checkpoint = OmegaConf.create(
            {
                "_target_": "walrus.trainer.checkpoints.CheckPointer",
                "save_dir": str(resolved.experiment_dir / "checkpoints"),
                "load_checkpoint_path": resume_checkpoint_path,
                "coalesced_checkpoint_path": source_checkpoint_path if resume_checkpoint_path is None else None,
                "save_best": True,
                "align_fields": True,
                "load_chkpt_after_finetuning_expansion": False,
                "prioritize_resume": bool(model_cfg.get("prioritize_resume", True)),
            }
        )
        # Respect base Walrus config for checkpoint frequency unless explicitly set
        if "checkpoint_frequency" in training_cfg:
            walrus_cfg.checkpoint.checkpoint_frequency = int(training_cfg["checkpoint_frequency"])
        walrus_cfg.trainer.max_epoch = 1 if max_train_steps is not None else int(
            training_cfg.get("max_epochs", walrus_cfg.trainer.max_epoch)
        )
        if max_train_steps is not None:
            walrus_cfg.trainer.val_frequency = 10**9
            walrus_cfg.trainer.rollout_val_frequency = 10**9
            walrus_cfg.trainer.short_validation_length = 1
        walrus_cfg.trainer.grad_acc_steps = int(
            training_cfg.get("grad_acc_steps", walrus_cfg.trainer.grad_acc_steps)
        )
        walrus_cfg.optimizer.lr = float(training_cfg.get("learning_rate", walrus_cfg.optimizer.lr))
        for key in ("val_frequency", "rollout_val_frequency", "max_rollout_steps"):
            if key in training_cfg:
                walrus_cfg.trainer[key] = int(training_cfg[key])
        if "max_rollout_steps" in training_cfg:
            walrus_cfg.data.module_parameters.max_rollout_steps = int(training_cfg["max_rollout_steps"])
        if bool(pipeline_cfg.get("generate_rollout_visuals_after_train", False)):
            walrus_cfg.trainer.dump_prediction_to_disk = True
        if hasattr(walrus_cfg, "finetuning_mods"):
            walrus_cfg.finetuning_mods = OmegaConf.create(
                OmegaConf.to_container(walrus_cfg.finetuning_mods, resolve=True)
            )
        config_metadata = {
            key: value for key, value in metadata.items() if key != "field_to_index_map"
        }
        walrus_cfg.walrus_tusk = OmegaConf.create(
            {
                "adapter_version": 1,
                "base_config": resolved.base_config_name,
                "base_config_path": str(resolved.base_config_path),
                "user_config_path": str(resolved.user_config_path),
                "source_experiment_config_path": str(resolved.user_config_path),
                "base_walrus_config_path": str(resolved.base_config_path),
                "effective_walrus_config_path": str(resolved.effective_config_path),
                "config_generation_mode": "walrus_tusk_adapter_v1",
                "effective_config_hash": resolved.effective_config_hash,
                "source_checkpoint_path": source_checkpoint_path,
                **config_metadata,
            }
        )

    return walrus_cfg, metadata, old_field_map


def _checkpoint_payload_path(checkpoint_dir: Path) -> Path:
    full = checkpoint_dir / "last" / "full_checkpoint.pt"
    return full if full.exists() else checkpoint_dir / "last"


def _manifest_payload(
    *,
    resolved: ResolvedExperimentConfig,
    walrus_cfg: DictConfig,
    adapter_metadata: dict[str, Any],
    checkpoint_path: Path | None,
    dry_run: bool,
    cpu_compat_shim_enabled: bool = False,
) -> dict[str, Any]:
    training_cfg = resolved.experiment_cfg.get("training", {})
    return {
        "adapter_version": 1,
        "artifact_layout_version": 1,
        "dry_run": dry_run,
        "base_config": resolved.base_config_name,
        "base_config_path": str(resolved.base_config_path),
        "user_config_path": str(resolved.user_config_path),
        "source_experiment_config_path": str(resolved.user_config_path),
        "base_walrus_config_path": str(resolved.base_config_path),
        "effective_config_path": str(resolved.effective_config_path),
        "effective_walrus_config_path": str(resolved.effective_config_path),
        "restart_config_path": str(resolved.restart_config_path),
        "effective_config_hash": resolved.effective_config_hash,
        "config_generation_mode": "walrus_tusk_adapter_v1",
        "experiment_dir": str(resolved.experiment_dir),
        "walrus_config_path": str(resolved.effective_config_path),
        "source_checkpoint_path": walrus_cfg.checkpoint.get("coalesced_checkpoint_path"),
        "resume_checkpoint_path": walrus_cfg.checkpoint.get("load_checkpoint_path"),
        "latest_checkpoint_path": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
        "epochs_completed": int(training_cfg.get("max_epochs", walrus_cfg.trainer.max_epoch))
        if isinstance(training_cfg, dict) and not dry_run
        else 0,
        "steps_completed": None,
        "cpu_compat_shim_enabled": cpu_compat_shim_enabled,
        **adapter_metadata,
    }


def _portable_manifest_payload(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    resolved: ResolvedExperimentConfig,
    checkpoint_path: Path | None,
) -> dict[str, Any]:
    payload = dict(manifest)
    effective_config = relative_artifact_path(
        resolved.effective_config_path,
        manifest_path=manifest_path,
    )
    restart_config = relative_artifact_path(
        resolved.restart_config_path,
        manifest_path=manifest_path,
    )
    latest_checkpoint = relative_artifact_path(
        checkpoint_path,
        manifest_path=manifest_path,
    )
    payload["manifest_path"] = str(manifest_path)
    paths = {
        "effective_config": effective_config,
        "effective_walrus_config": effective_config,
        "walrus_config": effective_config,
        "restart_config": restart_config,
    }
    if latest_checkpoint is not None:
        paths["latest_checkpoint"] = latest_checkpoint
    payload["paths"] = paths
    schema_path = payload.get("schema_path")
    if isinstance(schema_path, str) and schema_path:
        portable_schema_path = relative_artifact_path(
            Path(schema_path),
            manifest_path=manifest_path,
        )
        payload["schema_path"] = portable_schema_path
        payload["paths"]["schema"] = portable_schema_path
    converted_root = payload.get("converted_root")
    if isinstance(converted_root, str) and converted_root:
        portable_converted_root = relative_artifact_path(
            Path(converted_root),
            manifest_path=manifest_path,
        )
        payload["converted_root"] = portable_converted_root
        payload["paths"]["converted_root"] = portable_converted_root
    payload["effective_config_path"] = effective_config
    payload["effective_walrus_config_path"] = effective_config
    payload["walrus_config_path"] = effective_config
    payload["restart_config_path"] = restart_config
    payload["latest_checkpoint_path"] = latest_checkpoint
    payload["experiment_dir"] = relative_artifact_path(
        resolved.experiment_dir,
        manifest_path=manifest_path,
    )
    return payload


def write_run_artifacts(
    *,
    resolved: ResolvedExperimentConfig,
    walrus_cfg: DictConfig,
    adapter_metadata: dict[str, Any],
    checkpoint_path: Path | None,
    dry_run: bool,
    cpu_compat_shim_enabled: bool = False,
) -> dict[str, Any]:
    resolved.experiment_dir.mkdir(parents=True, exist_ok=True)
    effective_hash = hashlib.sha256(
        OmegaConf.to_yaml(walrus_cfg, resolve=True).encode("utf-8")
    ).hexdigest()
    if "walrus_tusk" in walrus_cfg:
        with open_dict(walrus_cfg):
            walrus_cfg.walrus_tusk.effective_config_hash = effective_hash
    OmegaConf.save(walrus_cfg, resolved.effective_config_path)
    restart_payload = {
        "base_config": resolved.base_config_name,
        "experiment": resolved.experiment_cfg.get("experiment", {}),
        "model": {
            "resume_checkpoint_path": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
            "prioritize_resume": True,
        },
        "training": resolved.experiment_cfg.get("training", {}),
    }
    write_yaml(resolved.restart_config_path, restart_payload)
    manifest = _manifest_payload(
        resolved=resolved,
        walrus_cfg=walrus_cfg,
        adapter_metadata=adapter_metadata,
        checkpoint_path=checkpoint_path,
        dry_run=dry_run,
        cpu_compat_shim_enabled=cpu_compat_shim_enabled,
    )
    manifest["effective_config_hash"] = effective_hash
    write_yaml(
        resolved.manifest_path,
        _portable_manifest_payload(
            manifest,
            manifest_path=resolved.manifest_path,
            resolved=resolved,
            checkpoint_path=checkpoint_path,
        ),
    )
    if checkpoint_path is not None:
        sidecar_dir = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
        sidecar_manifest_path = sidecar_dir / "walrus_tusk_manifest.yaml"
        write_yaml(
            sidecar_manifest_path,
            _portable_manifest_payload(
                manifest,
                manifest_path=sidecar_manifest_path,
                resolved=resolved,
                checkpoint_path=checkpoint_path,
            ),
        )
    report = {
        "checkpoint_path": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
        "report_path": str(resolved.report_path),
        "manifest_path": str(resolved.manifest_path),
        "effective_config_path": str(resolved.effective_config_path),
        "effective_walrus_config_path": str(resolved.effective_config_path),
        "restart_config_path": str(resolved.restart_config_path),
        "source_experiment_config_path": str(resolved.user_config_path),
        "base_walrus_config_path": str(resolved.base_config_path),
        "config_generation_mode": "walrus_tusk_adapter_v1",
        "distribution": str(walrus_cfg.distribution.distribution_type),
        "model_backend": "walrus",
        "dry_run": dry_run,
        "checkpoint_loaded": walrus_cfg.checkpoint.get("coalesced_checkpoint_path") is not None
        or walrus_cfg.checkpoint.get("load_checkpoint_path") is not None,
        **adapter_metadata,
    }
    resolved.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class _CPUCompatShim:
    def __init__(self) -> None:
        self.enabled = False
        self._orig: dict[str, Any] = {}

    def __enter__(self) -> "_CPUCompatShim":
        if torch.cuda.is_available():
            return self
        self.enabled = True
        replacements = {
            "max_memory_allocated": lambda *a, **k: 0,
            "reset_peak_memory_stats": lambda *a, **k: None,
            "empty_cache": lambda *a, **k: None,
        }
        for name, value in replacements.items():
            self._orig[name] = getattr(torch.cuda, name, None)
            setattr(torch.cuda, name, value)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for name, value in self._orig.items():
            if value is None:
                try:
                    delattr(torch.cuda, name)
                except AttributeError:
                    pass
            else:
                setattr(torch.cuda, name, value)


def run_walrus_dry_run(
    *,
    resolved: ResolvedExperimentConfig,
    walrus_cfg: DictConfig,
    adapter_metadata: dict[str, Any],
) -> dict[str, Any]:
    converted_root = Path(adapter_metadata["converted_root"])
    if not converted_root.exists():
        raise FileNotFoundError(f"Converted dataset root does not exist: {converted_root}")
    if not (converted_root / "data" / "train").exists():
        raise FileNotFoundError(f"Converted train split does not exist: {converted_root / 'data' / 'train'}")
    checkpoint = walrus_cfg.checkpoint.get("coalesced_checkpoint_path")
    if checkpoint is not None and not Path(str(checkpoint)).exists():
        raise FileNotFoundError(f"Walrus source checkpoint does not exist: {checkpoint}")
    return write_run_artifacts(
        resolved=resolved,
        walrus_cfg=walrus_cfg,
        adapter_metadata=adapter_metadata,
        checkpoint_path=None,
        dry_run=True,
    )


def run_walrus_training(
    *,
    resolved: ResolvedExperimentConfig,
    walrus_cfg: DictConfig,
    adapter_metadata: dict[str, Any],
    old_field_index_map: dict[str, int],
) -> dict[str, Any]:
    walrus_train_module = import_module("walrus.train")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_distributed = walrus_cfg.distribution.distribution_type.upper() != "LOCAL" and world_size > 1
    device_mesh = walrus_train_module.configure_distribution(walrus_cfg)
    (
        walrus_cfg,
        experiment_name,
        experiment_folder,
        checkpoint_folder,
        _artifact_folder,
        viz_folder,
        _ignored_old_field_index_map,
    ) = walrus_train_module.configure_experiment(walrus_cfg, rank, is_distributed)
    _configure_walrus_logging(experiment_folder=experiment_folder, rank=rank)
    wandb_enabled = bool(walrus_cfg.logger.wandb)
    if rank == 0 and wandb_enabled:
        config_for_wandb = OmegaConf.to_container(walrus_cfg, resolve=True)
        config_for_wandb["world_size"] = world_size
        config_for_wandb["global_batch_size"] = (
            int(walrus_cfg.data.module_parameters.batch_size) * world_size
        ) * int(walrus_cfg.trainer.grad_acc_steps)
    with _CPUCompatShim() as shim:
        try:
            if rank == 0 and wandb_enabled:
                wandb_init_kwargs = {
                    "project": str(walrus_cfg.logger.wandb_project_name),
                    "group": str(
                        walrus_cfg.logger.get(
                            "wandb_group", f"{walrus_cfg.data.wandb_data_name}"
                        )
                    ),
                    "config": config_for_wandb,
                    "name": experiment_name,
                }
                if walrus_cfg.logger.get("wandb_tags") is not None:
                    wandb_init_kwargs["tags"] = list(walrus_cfg.logger.wandb_tags)
                walrus_train_module.wandb.init(**wandb_init_kwargs)
            walrus_train_module.train(
                walrus_cfg,
                experiment_name,
                experiment_folder,
                viz_folder,
                old_field_index_map,
                world_size,
                rank,
                local_rank,
                device_mesh=device_mesh,
            )
        finally:
            if rank == 0 and wandb_enabled:
                walrus_train_module.wandb.finish()
    checkpoint_path = _checkpoint_payload_path(Path(checkpoint_folder))
    if rank == 0:
        return write_run_artifacts(
            resolved=resolved,
            walrus_cfg=walrus_cfg,
            adapter_metadata=adapter_metadata,
            checkpoint_path=checkpoint_path,
            dry_run=False,
            cpu_compat_shim_enabled=shim.enabled,
        )
    return {}

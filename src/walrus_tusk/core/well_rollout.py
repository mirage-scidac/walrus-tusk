"""Training-faithful autoregressive rollout for The Well-format datasets, built on Walrus.

Walrus does the work; this module wires it together without a Trainer:

* data: ``walrus.data.multidataset.MixedWellDataset`` built exactly as
  ``MixedWellDataModule.rollout_val_datasets`` (full-trajectory mode, the run's datamodule
  arguments and that datamodule class's own defaults), one dataset per trajectory file. It also
  builds the field-to-index map and the per-sample ``field_indices``, as in training;
* model: ``hydra.utils.instantiate(cfg.model)`` with ``n_states = max(field map) + 1`` (as
  ``walrus.train``); weights loaded strictly (``walrus_tusk.core.checkpoints``) from a DCP
  directory (via Walrus' ``CheckPointLoader``), a ``full_checkpoint.pt`` or a merged ``.pt``;
* normalization: the run's ``trainer.revin``;
* loop: ``walrus.trainer.Trainer.rollout_model(..., train=False)``, inside autocast with the
  run's ``enable_amp`` / ``amp_type`` as in ``Trainer.validation_loop``; TF32 matmuls.

Fields: variable fields must match the config exactly; a constant in a file but not in the config
is an error. Constants listed in the config that the loader does not provide are skipped with a
warning; one that the training data provides but a rollout file lacks is an error (checked
against the first training file when it is readable, otherwise a warning says it was not). ``null`` trainer settings in the effective
config mean Walrus' defaults (Walrus never received them).

Adapted from ``walrus-st`` (``src/walrus_st/cli/clean_rollout.py``, version of 2026-09-14).
walrus-tusk additions:

* ``num_rollout_steps=None`` (default) rolls out each trajectory to its end;
* each trajectory gets its own seed (``trajectory_seed``) so stochastic layers such as Walrus'
  patch jitter do not depend on trajectory order, sharding or resumption;
* ``shard_index`` / ``num_shards`` split the trajectories across processes (one GPU each);
* ``skip_existing`` resumes an interrupted run;
* a JSON manifest records software versions, settings, seeds and per-trajectory lengths;
* comparison videos are opt-in.
"""
from __future__ import annotations

import json
import platform
import random
import subprocess
import zlib
from dataclasses import dataclass
import os
from pathlib import Path
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from hydra.utils import instantiate
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
from the_well.data.utils import flatten_field_names

from walrus.data.inflated_dataset import BatchInflatedWellDataset
from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter
from walrus_tusk.core.checkpoints import (
    checkpoint_fingerprint,
    load_model_weights,
    resolve_checkpoint,
    sha256_file,
)

HDF5_SUFFIXES = {".h5", ".hdf5"}
# Stand-in for "no cap": the_well yields min(T - input frames, max_rollout_steps) output frames.
_UNCAPPED_STEPS = 10**9


@dataclass(frozen=True)
class CleanRolloutPlan:
    checkpoint_path: Path
    effective_config_path: Path
    dataset_path: Path
    output_path: Path
    files: tuple[Path, ...]
    cfg: DictConfig
    dataset_id: str
    field_to_index_map: dict[str, int]
    variable_field_names: tuple[str, ...]
    constant_field_names: tuple[str, ...]
    first_dataset: BatchInflatedWellDataset
    num_rollout_steps: int | None
    training_reference: Path
    training_constants: list[str] | None  # None: training data unreadable, not checked


@dataclass(frozen=True)
class SampleArtifacts:
    ypred_path: Path
    yref_path: Path
    video_path: Path | None


def _log(message: str) -> None:
    print(f"[well-rollout] {message}", flush=True)


def _warn(message: str) -> None:
    _log(f"WARNING: {message}")
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _name_list(cfg: DictConfig, key: str) -> tuple[str, ...]:
    values = (
        cfg.get("walrus_tusk", {}).get(key)
        or cfg.get("walrus_st", {}).get(key)
        or cfg.get("data", {}).get(key)
        or []
    )
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise ValueError(f"Effective config {key} must be a sequence of field names")
    return tuple(str(value) for value in values)


def _hdf5_files(source: Path) -> tuple[Path, ...]:
    if source.is_file() and source.suffix.lower() in HDF5_SUFFIXES:
        return (source,)
    if source.is_dir():
        files = tuple(
            sorted(
                path
                for path in source.iterdir()
                if path.is_file() and path.suffix.lower() in HDF5_SUFFIXES
            )
        )
        if files:
            return files
    raise ValueError(
        "dataset_path must be an HDF5 file or a directory containing HDF5 files: "
        f"{source}"
    )


def _default_output_path(checkpoint_path: Path) -> Path:
    if checkpoint_path.is_file():  # merged .pt
        return checkpoint_path.parent / checkpoint_path.stem
    if checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent / checkpoint_path.name
    return checkpoint_path.parent / checkpoint_path.name


_DATA_SPLITS = ("train", "val", "rollout_val", "test", "rollout_test")


def _datamodule_parameters(cfg: DictConfig) -> dict[str, Any]:
    """The run's datamodule arguments, completed with that datamodule class's own defaults.

    Reading defaults from the configured class (``data.module_parameters._target_``, e.g.
    Walrus' ``MixedWellDataModule`` or walrus-tusk's ``SplitLimitedMixedWellDataModule``) keeps
    them identical to training instead of restating them here.
    """
    import importlib
    import inspect

    from walrus.data.multidatamodule import MixedWellDataModule

    params = _mapping(cfg.get("data", {}).get("module_parameters"), name="data.module_parameters")
    target = params.get("_target_")
    datamodule_cls: Any = MixedWellDataModule
    if target:
        module_name, _, class_name = str(target).rpartition(".")
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            # walrus-st (a walrus-tusk fork) names the same datamodule under walrus_st.*.
            if not module_name.startswith("walrus_st."):
                raise
            substitute = "walrus_tusk." + module_name.split(".", 1)[1]
            _log(f"datamodule {target} is not installed; using {substitute}.{class_name}")
            module = importlib.import_module(substitute)
        datamodule_cls = getattr(module, class_name)
    resolved = {
        name: parameter.default
        for name, parameter in inspect.signature(datamodule_cls.__init__).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    resolved.update({k: v for k, v in params.items() if not k.startswith("_")})
    return resolved


def _rollout_val_dataset_kws(dataset_kws: Any, dataset_id: str) -> dict[str, Any] | None:
    """``dataset_kws`` for the rollout-validation split, normalized as MixedWellDataModule does."""
    from walrus.data.utils import get_dict_depth

    if not dataset_kws:
        return None
    kws = _mapping(dataset_kws, name="data.module_parameters.dataset_kws")
    if get_dict_depth(kws) == 1:  # one dict for every dataset and split
        kws = {dataset_id: kws}
    if not set(kws).issubset(_DATA_SPLITS):  # {dataset: kwargs}: same for every split
        kws = {split: kws for split in _DATA_SPLITS}
    rollout_val = kws.get("rollout_val") or {}
    return rollout_val.get(dataset_id)


def _dataset_info(params: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    well_dataset_info = _mapping(params.get("well_dataset_info"), name="well_dataset_info")
    if dataset_id in well_dataset_info:
        return _mapping(well_dataset_info[dataset_id], name=f"well_dataset_info.{dataset_id}")
    if len(well_dataset_info) == 1:
        return _mapping(next(iter(well_dataset_info.values())), name="well_dataset_info entry")
    return {}


def _training_split_dir(cfg: DictConfig, dataset_id: str) -> Path:
    """Where Walrus reads the training split (the_well: ``<path>/data/train``)."""
    params = _datamodule_parameters(cfg)
    path = _dataset_info(params, dataset_id).get("path")
    if path:
        return Path(str(path)) / "data" / "train"
    base = params.get("well_base_path") or cfg.get("data", {}).get("well_base_path") or ""
    return Path(str(base)) / dataset_id / "data" / "train"


def _training_constants(cfg: DictConfig, dataset_id: str) -> tuple[Path, list[str] | None]:
    """Constants the loader provides for the first training file (None if unreadable)."""
    train_dir = _training_split_dir(cfg, dataset_id)
    try:
        first = _hdf5_files(train_dir)[0]
        dataset = _build_dataset(cfg=cfg, dataset_id=dataset_id, hdf5_path=first, num_rollout_steps=1)
    except (OSError, ValueError, AssertionError):
        return train_dir, None
    return first, _constant_names(_inner(dataset).original_metadata)


def _build_dataset(
    *,
    cfg: DictConfig,
    dataset_id: str,
    hdf5_path: Path,
    num_rollout_steps: int | None,
) -> Any:
    """Walrus' rollout-validation dataset for one trajectory file.

    Same construction as ``MixedWellDataModule.rollout_val_datasets`` (``MixedWellDataset`` in
    full-trajectory mode, ``max_dt_stride = min_dt_stride``, the run's field-index override),
    restricted to one file: the_well's full-trajectory mode cuts every trajectory of a dataset
    to the shortest one, so each trajectory gets its own dataset. ``MixedWellDataset`` also
    builds the field-to-index map and attaches ``field_indices`` to each sample, as in training.
    """
    from walrus.data.multidataset import MixedWellDataset

    params = _datamodule_parameters(cfg)
    info = _dataset_info(params, dataset_id)
    info.update(
        {
            "path": str(hdf5_path.parent),
            "include_filters": [hdf5_path.name],
            "exclude_filters": [],
        }
    )
    if params.get("transform") is not None:
        raise NotImplementedError("data.module_parameters.transform is not supported in rollout")
    inner_dataset_type = params.get("inner_dataset_type")
    if isinstance(inner_dataset_type, (dict, DictConfig)):
        inner_dataset_type = instantiate(inner_dataset_type)
    field_index_map_override = _mapping(
        cfg.get("data", {}).get("field_index_map_override"),
        name="data.field_index_map_override",
    )
    if not field_index_map_override:
        raise ValueError("Effective config data.field_index_map_override is required")
    min_dt_stride = int(params["min_dt_stride"])
    return MixedWellDataset(
        well_base_path=params.get("well_base_path") or cfg.get("data", {}).get("well_base_path") or "",
        well_dataset_info={dataset_id: info},
        well_split_name=None,  # ``path`` is the directory holding the file
        use_normalization=bool(params["use_normalization"]),
        return_grid=bool(params["return_grid"]),
        normalize_time_grid=bool(params["normalize_time_grid"]),
        max_rollout_steps=_UNCAPPED_STEPS if num_rollout_steps is None else num_rollout_steps,
        n_steps_input=int(params["n_steps_input"]),
        n_steps_output=int(params["n_steps_output"]),
        full_trajectory_mode=True,
        min_dt_stride=min_dt_stride,
        max_dt_stride=min_dt_stride,
        start_output_steps_at_t=int(params["start_rollout_valid_output_at_t"]),
        global_field_transforms=params.get("global_field_transforms") or {},
        storage_options=params.get("storage_kwargs"),
        prefetch_field_names=False,
        field_index_map_override=dict(field_index_map_override),
        inner_dataset_type=inner_dataset_type or BatchInflatedWellDataset,
        dataset_kws=_rollout_val_dataset_kws(params.get("dataset_kws"), dataset_id),
    )


def _inner(dataset: Any) -> BatchInflatedWellDataset:
    if len(dataset.sub_dsets) != 1:
        raise ValueError(f"Expected one inner dataset, found {len(dataset.sub_dsets)}")
    return dataset.sub_dsets[0]


def _constant_names(metadata: Any) -> list[str]:
    return [
        str(name)
        for names in metadata.constant_field_names.values()
        for name in names
    ]


def _validate_field_contract(
    dataset: Any,
    variable_field_names: tuple[str, ...],
    constant_field_names: tuple[str, ...],
) -> None:
    original_metadata = _inner(dataset).original_metadata
    actual_variables = tuple(
        str(name)
        for name in flatten_field_names(original_metadata, include_constants=False)
    )
    actual_constants = tuple(_constant_names(original_metadata))
    if actual_variables != variable_field_names:
        raise ValueError(
            "Validation HDF5 variable-field order does not match the effective config: "
            f"file={actual_variables}, config={variable_field_names}"
        )
    # Constants: what the training loader provides is authoritative. A config may list
    # constants the loader never reads (e.g. scalars stored as HDF5 root attributes rather than
    # in t0_fields); training ran without them, so rollout must too. Constants present in the
    # file but absent from the config are an error.
    unexpected = [name for name in actual_constants if name not in constant_field_names]
    if unexpected:
        raise ValueError(
            "Validation HDF5 provides constant fields the effective config does not list: "
            f"{unexpected} (file={actual_constants}, config={constant_field_names})"
        )
    expected_order = tuple(name for name in constant_field_names if name in actual_constants)
    if actual_constants != expected_order:
        raise ValueError(
            "Validation HDF5 constant-field order does not match the effective config: "
            f"file={actual_constants}, config={constant_field_names}"
        )


def _check_against_training(
    dataset: Any, training_constants: list[str] | None, *, trajectory: Path
) -> None:
    if training_constants is None:
        return
    provided = set(_constant_names(_inner(dataset).original_metadata))
    lacking = [name for name in training_constants if name not in provided]
    if lacking:
        raise ValueError(
            f"{trajectory.name} lacks constant fields {lacking} that the training data provides; "
            "the model was trained with them"
        )


def _unloaded_constants(dataset: Any, constant_field_names: tuple[str, ...]) -> list[str]:
    """Configured constants the training data loader does not provide (and training never saw)."""
    loaded = set(_constant_names(_inner(dataset).original_metadata))
    return [name for name in constant_field_names if name not in loaded]


def _prepare_plan(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    num_rollout_steps: int | None,
    output_path: str | Path | None,
) -> CleanRolloutPlan:
    if num_rollout_steps is not None and num_rollout_steps < 1:
        raise ValueError("num_rollout_steps must be positive (or None for full trajectories)")
    checkpoint, _ = resolve_checkpoint(checkpoint_path)
    effective_config = Path(effective_config_path).expanduser().resolve()
    if not effective_config.is_file():
        raise FileNotFoundError(f"Effective config not found: {effective_config}")
    cfg = OmegaConf.load(effective_config)
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"Expected a Walrus DictConfig in {effective_config}")

    source = Path(dataset_path).expanduser().resolve()
    files = _hdf5_files(source)
    dataset_id = str(cfg.get("data", {}).get("wandb_data_name", ""))
    if not dataset_id:
        raise ValueError("Effective config data.wandb_data_name is required")
    variable_field_names = _name_list(cfg, "variable_field_names")
    constant_field_names = _name_list(cfg, "constant_field_names")
    if not variable_field_names:
        raise ValueError("Effective config must define variable_field_names")

    first_dataset = _build_dataset(
        cfg=cfg,
        dataset_id=dataset_id,
        hdf5_path=files[0],
        num_rollout_steps=num_rollout_steps,
    )
    _validate_field_contract(first_dataset, variable_field_names, constant_field_names)
    training_reference, training_constants = _training_constants(cfg, dataset_id)
    _check_against_training(first_dataset, training_constants, trajectory=files[0])
    resolved_output = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(checkpoint)
    )
    return CleanRolloutPlan(
        checkpoint_path=checkpoint,
        effective_config_path=effective_config,
        dataset_path=source,
        output_path=resolved_output,
        files=files,
        cfg=cfg,
        dataset_id=dataset_id,
        # Built by MixedWellDataset from the override + the dataset's fields, as in training.
        field_to_index_map=dict(first_dataset.field_to_index_map),
        variable_field_names=variable_field_names,
        constant_field_names=constant_field_names,
        first_dataset=first_dataset,
        num_rollout_steps=num_rollout_steps,
        training_reference=training_reference,
        training_constants=training_constants,
    )


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(value)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda:0")
    return resolved


def _load_model(plan: CleanRolloutPlan, device: torch.device) -> torch.nn.Module:
    # As walrus.train: n_states = max(field_to_index_map) + 1.
    total_input_fields = max(plan.field_to_index_map.values()) + 1
    model: torch.nn.Module = instantiate(plan.cfg.model, n_states=total_input_fields)
    if hasattr(plan.cfg, "finetuning_mods") and hasattr(model, "add_ft_options"):
        model.add_ft_options(plan.cfg.finetuning_mods)

    load_model_weights(model, plan.checkpoint_path)  # strict for every checkpoint kind
    model.to(device)
    model.eval()
    return model


def _sample_batch(dataset: Any) -> dict[str, Any]:
    """The trajectory's single sample, indexed as Walrus' rollout-validation loader does."""
    if len(dataset) != 1:
        raise ValueError(
            "clean_rollout expects exactly one trajectory per HDF5 file; "
            f"found {len(dataset)} in {_inner(dataset).files_paths}"
        )
    return dataset[[0]]  # BatchSampler-style index list -> batch of one, with field_indices/metadata


def _rollout_batch(
    *,
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    prediction_type: str,
    max_rollout_steps: int,
    revin: Any,
    model_epsilon: float,
    ensemble_size: int,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Walrus' own validation autoregression: ``walrus.trainer.Trainer.rollout_model``.

    Called unbound with a stand-in for the Trainer that carries exactly the attributes the
    method reads (set as Walrus' Trainer sets them), so the loop, RevIN, delta reconstruction
    and masking are Walrus' code. If a future Walrus reads another attribute, this fails with
    an AttributeError instead of silently diverging.
    """
    from types import SimpleNamespace

    from walrus.trainer import Trainer

    trainer_view = SimpleNamespace(
        device=device,
        prediction_type=prediction_type,
        revin=revin,
        model_epsilon=model_epsilon,
        max_rollout_steps=max_rollout_steps,
        validation_one_step_ensemble_size=ensemble_size,
        masked_loss_for_objects=True,  # Walrus Trainer default
        amp_type=amp_dtype,
    )
    return Trainer.rollout_model(
        trainer_view, model, batch, ChannelsFirstWithTimeFormatter(), train=False
    )


def _remove_walrus_padding(
    tensor: torch.Tensor,
    *,
    padded_field_mask: torch.Tensor,
    original_spatial_dims: int,
) -> torch.Tensor:
    mask = padded_field_mask.to(tensor.device)
    if mask.shape[0] != tensor.shape[-1]:
        mask = mask[: tensor.shape[-1]]
    tensor = tensor[..., mask]
    while tensor.ndim - 3 > original_spatial_dims:
        if tensor.shape[-2] != 1:
            raise ValueError(
                "Walrus added a non-singleton spatial dimension that cannot be removed: "
                f"shape={tuple(tensor.shape)}, original_spatial_dims={original_spatial_dims}"
            )
        tensor = tensor.squeeze(-2)
    return tensor


# walrus.trainer.Trainer defaults. walrus-tusk effective configs can carry explicit nulls for
# trainer keys that Walrus itself never received (absent from extended_config.yaml), so a null
# means "Walrus default" here, exactly as in training.
_TRAINER_DEFAULTS = {
    "prediction_type": "delta",
    "epsilon": 1e-5,
    "validation_one_step_ensemble_size": 1,
    "enable_amp": False,
    "amp_type": "float16",
}


def _trainer_setting(cfg: DictConfig, key: str) -> Any:
    value = cfg.trainer.get(key)
    return _TRAINER_DEFAULTS[key] if value is None else value


PRECISIONS = ("config", "fp32", "bf16", "fp16")


def _autocast_settings(cfg: DictConfig, precision: str) -> tuple[bool, torch.dtype]:
    """(autocast enabled, autocast dtype) for a precision choice.

    ``config`` follows the run's ``trainer.enable_amp`` / ``amp_type`` (as in training);
    ``fp32`` disables autocast (matmuls still use TF32); ``bf16`` / ``fp16`` force autocast.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision == "config":
        return bool(_trainer_setting(cfg, "enable_amp")), _amp_dtype(cfg)
    if precision == "fp32":
        return False, _amp_dtype(cfg)
    return True, torch.bfloat16 if precision == "bf16" else torch.float16


def _amp_dtype(cfg: DictConfig) -> torch.dtype:
    return torch.bfloat16 if str(_trainer_setting(cfg, "amp_type")) == "bfloat16" else torch.float16


def _checkpoint_label(checkpoint_path: Path) -> str:
    return checkpoint_path.stem if checkpoint_path.is_file() else checkpoint_path.name


def _print_plan(plan: CleanRolloutPlan) -> None:
    first_frames = int(_inner(plan.first_dataset).n_steps_output)
    _log(f"checkpoint={plan.checkpoint_path}")
    _log(f"effective_config={plan.effective_config_path}")
    _log(f"dataset={plan.dataset_path} ({len(plan.files)} HDF5 file(s))")
    _log(f"output={plan.output_path}")
    _log(
        "fields="
        f"{list(plan.variable_field_names)}; constants={list(plan.constant_field_names)}; "
        f"model_states={max(plan.field_to_index_map.values()) + 1}"
    )
    unloaded = _unloaded_constants(plan.first_dataset, plan.constant_field_names)
    if unloaded:
        _warn(
            f"configured constants {unloaded} are not provided by the data loader (not in "
            "t0_fields); " + (
                "the training data lacks them too, so training ran without them"
                if plan.training_constants is not None
                else "training probably ran without them too (not verified)"
            )
        )
    if plan.training_constants is None:
        _warn(
            f"training data not readable at {plan.training_reference}; constant fields were "
            "checked against the config only"
        )
    else:
        _log(f"constants checked against training file {plan.training_reference}")
    _log(
        f"first_file={plan.files[0].name}; input_frames={_inner(plan.first_dataset).n_steps_input}; "
        f"rollout_frames={first_frames}"
    )


def trajectory_seed(base_seed: int, trajectory_name: str) -> int:
    """Seed for one trajectory: depends only on the base seed and the file name."""
    return (int(base_seed) + zlib.crc32(trajectory_name.encode("utf-8"))) % (2**31)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def _git_commit(path: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    if not commit:
        return None
    return commit + ("+dirty" if dirty.stdout.strip() else "")


def _package_info(module: Any) -> dict[str, Any]:
    path = Path(getattr(module, "__file__", "") or ".").resolve().parent
    return {
        "version": getattr(module, "__version__", None),
        "path": str(path),
        "git_commit": _git_commit(path),
    }


def _environment_info() -> dict[str, Any]:
    import the_well
    import walrus

    import walrus_tusk

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "walrus": _package_info(walrus),
        "the_well": _package_info(the_well),
        "walrus_tusk": _package_info(walrus_tusk),
        "hostname": platform.node(),
    }


def _manifest_path(output_path: Path, shard_index: int, num_shards: int) -> Path:
    if num_shards == 1:
        return output_path / "rollout_manifest.json"
    return output_path / f"rollout_manifest_shard{shard_index:03d}of{num_shards:03d}.json"


# --------------------------------------------------------------------------------------------
# Reusable inference on Walrus plumbing (rollout, latent extraction).
# --------------------------------------------------------------------------------------------


@dataclass
class WellTrajectory:
    """One trajectory file as Walrus' rollout-validation loader presents it."""

    index: int  # position in the sorted file list
    path: Path
    dataset: Any
    batch: dict[str, Any]
    seed: int

    @property
    def input_steps(self) -> int:
        return int(self.batch["input_fields"].shape[1])

    @property
    def rollout_frames(self) -> int:
        return int(self.batch["output_fields"].shape[1])

    @property
    def trajectory_frames(self) -> int:
        return int(_inner(self.dataset).n_steps_per_trajectory[0])

    @property
    def start_step(self) -> int:
        """Index of the last input frame; output frame ``i`` is timestep ``start_step + 1 + i``."""
        return self.input_steps - 1


def teacher_forced_batch(batch: dict[str, Any], step: int) -> dict[str, Any]:
    """One-step batch whose inputs are the true frames ``step .. step + input_steps - 1``.

    Built from the trajectory's own batch (inputs followed by the true outputs), with the time
    grids sliced alike, so ``Trainer.rollout_model`` makes exactly one prediction.
    """
    n_in = int(batch["input_fields"].shape[1])
    n_out = int(batch["output_fields"].shape[1])
    if not 0 <= step < n_out:
        raise ValueError(f"teacher-forced step {step} outside 0..{n_out - 1}")
    full = torch.cat([batch["input_fields"], batch["output_fields"]], dim=1)
    window = dict(batch)
    window["input_fields"] = full[:, step : step + n_in]
    window["output_fields"] = full[:, step + n_in : step + n_in + 1]
    if "input_time_grid" in batch and "output_time_grid" in batch:
        times = torch.cat([batch["input_time_grid"], batch["output_time_grid"]], dim=1)
        window["input_time_grid"] = times[:, step : step + n_in]
        window["output_time_grid"] = times[:, step + n_in : step + n_in + 1]
    return window


class WellInference:
    """A loaded model plus the run's Walrus settings, for rollouts on The Well-format files.

    ``trajectory(i)`` loads file ``i`` with Walrus' dataset (field checks included) and
    ``rollout(batch)`` runs ``walrus.trainer.Trainer.rollout_model``. Forward hooks attached to
    ``model`` see exactly the activations of a training-faithful rollout.
    """

    def __init__(self, plan: CleanRolloutPlan, *, device: str = "auto", precision: str = "config") -> None:
        self.plan = plan
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        self.device = _device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.model = _load_model(plan, self.device)
        self.revin = instantiate(plan.cfg.trainer.revin)(None, self.device)
        self.prediction_type = str(_trainer_setting(plan.cfg, "prediction_type"))
        self.model_epsilon = float(_trainer_setting(plan.cfg, "epsilon"))
        self.ensemble_size = int(_trainer_setting(plan.cfg, "validation_one_step_ensemble_size"))
        if self.ensemble_size < 1:
            raise ValueError("validation_one_step_ensemble_size must be positive")
        self.precision = precision
        self.amp_enabled, self.amp_dtype = _autocast_settings(plan.cfg, precision)

    @classmethod
    def load(
        cls,
        *,
        checkpoint_path: str | Path,
        effective_config_path: str | Path,
        dataset_path: str | Path,
        num_rollout_steps: int | None = None,
        device: str = "auto",
        precision: str = "config",
    ) -> "WellInference":
        plan = _prepare_plan(
            checkpoint_path=checkpoint_path,
            effective_config_path=effective_config_path,
            dataset_path=dataset_path,
            num_rollout_steps=num_rollout_steps,
            output_path=None,
        )
        _print_plan(plan)
        return cls(plan, device=device, precision=precision)

    def settings(self) -> dict[str, Any]:
        """Settings for a manifest / metadata record."""
        plan = self.plan
        return {
            "checkpoint": checkpoint_fingerprint(plan.checkpoint_path),
            "weights_loaded_strict": True,
            "effective_config_sha256": sha256_file(plan.effective_config_path),
            "variable_field_names": list(plan.variable_field_names),
            "constant_field_names": list(plan.constant_field_names),
            "configured_constants_not_loaded": _unloaded_constants(plan.first_dataset, plan.constant_field_names),
            "training_constants_checked_against": (
                str(plan.training_reference) if plan.training_constants is not None else None
            ),
            "training_constants": plan.training_constants,
            "field_to_index_map": dict(plan.field_to_index_map),
            "model_states": max(plan.field_to_index_map.values()) + 1,
            "prediction_type": self.prediction_type,
            "revin": str(plan.cfg.trainer.revin.get("_target_")),
            "epsilon": self.model_epsilon,
            "ensemble_size": self.ensemble_size,
            "precision": self.precision,
            "amp_enabled": self.amp_enabled,
            "amp_dtype": str(self.amp_dtype).replace("torch.", "") if self.amp_enabled else None,
            "config_amp": {
                "enable_amp": bool(_trainer_setting(plan.cfg, "enable_amp")),
                "amp_type": str(_trainer_setting(plan.cfg, "amp_type")),
            },
            "tf32": True,
            "seed_rule": "trajectory_seed(base_seed, file name) = (base_seed + crc32(name)) % 2**31",
            "data_loader": "walrus.data.multidataset.MixedWellDataset (rollout-validation construction)",
            "rollout_loop": "walrus.trainer.Trainer.rollout_model(train=False)",
        }

    def trajectory(self, index: int, *, base_seed: int = 0) -> WellTrajectory:
        plan = self.plan
        path = plan.files[index]
        dataset = (
            plan.first_dataset
            if index == 0
            else _build_dataset(
                cfg=plan.cfg,
                dataset_id=plan.dataset_id,
                hdf5_path=path,
                num_rollout_steps=plan.num_rollout_steps,
            )
        )
        _validate_field_contract(dataset, plan.variable_field_names, plan.constant_field_names)
        _check_against_training(dataset, plan.training_constants, trajectory=path)
        return WellTrajectory(
            index=index,
            path=path,
            dataset=dataset,
            batch=_sample_batch(dataset),
            seed=trajectory_seed(base_seed, path.name),
        )

    def rollout(
        self, batch: dict[str, Any], *, max_steps: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``Trainer.rollout_model`` on ``batch``; returns Walrus-shaped (padded) pred/ref."""
        if max_steps is None:
            max_steps = _UNCAPPED_STEPS if self.plan.num_rollout_steps is None else self.plan.num_rollout_steps
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, enabled=self.amp_enabled, dtype=self.amp_dtype
        ):
            return _rollout_batch(
                model=self.model,
                batch=batch,
                device=self.device,
                prediction_type=self.prediction_type,
                max_rollout_steps=max_steps,
                revin=self.revin,
                model_epsilon=self.model_epsilon,
                ensemble_size=self.ensemble_size,
                amp_dtype=self.amp_dtype,
            )

    def unpad(self, tensor: torch.Tensor, trajectory: WellTrajectory) -> torch.Tensor:
        """Drop Walrus' padded channels and singleton axes: ``(B, T, *spatial, variable fields)``."""
        return _remove_walrus_padding(
            tensor,
            padded_field_mask=trajectory.batch["padded_field_mask"],
            original_spatial_dims=int(_inner(trajectory.dataset).original_metadata.n_spatial_dims),
        )

    def seed(self, trajectory: WellTrajectory) -> None:
        _seed_everything(trajectory.seed)


def model_input_record(batch: dict[str, Any], field_to_index_map: dict[str, int]) -> dict[str, Any]:
    """What the model actually receives for one trajectory, read from the Walrus batch.

    Lists every input slot by field name (from ``field_indices`` and the run's field map),
    which of them are padding (e.g. the zero ``u_z`` of a 2D vector field), and any constant
    fields or scalars the loader supplied. Recorded per trajectory so that an input mismatch
    (an extra constant channel, a missing slot) is visible in the manifest, not only in the code.
    """
    index_to_name = {int(index): name for name, index in field_to_index_map.items()}
    indices = [int(i) for i in torch.as_tensor(batch["field_indices"]).flatten().tolist()]
    names = [index_to_name.get(i, f"<unmapped index {i}>") for i in indices]
    real = [bool(m) for m in torch.as_tensor(batch["padded_field_mask"]).flatten().tolist()]
    metadata = batch.get("metadata")
    constant_fields: list[str] = []
    constant_scalars: list[str] = []
    if metadata is not None:
        for group in (getattr(metadata, "constant_field_names", None) or {}).values():
            constant_fields.extend(str(name) for name in group)
        constant_scalars = [str(name) for name in (getattr(metadata, "constant_scalar_names", None) or [])]
    return {
        "input_channels": int(batch["input_fields"].shape[-1]),
        "input_fields": names,
        "input_field_indices": indices,
        "padded_input_fields": [name for name, keep in zip(names, real) if not keep],
        "constant_input_fields": constant_fields,
        "constant_input_scalars": constant_scalars,
    }


def first_step_mae(y_pred: torch.Tensor, y_ref: torch.Tensor, field_names: Sequence[str]) -> dict[str, float]:
    """Mean absolute error of the first rollout frame, per output field (unpadded tensors).

    The first frame is a one-step prediction from true inputs, so it should agree with the
    training-time one-step / short-rollout validation error; a large mismatch flags an
    evaluation-input problem before any rollout statistics are computed.
    """
    if y_pred.shape[-1] != len(field_names):
        raise ValueError(f"{y_pred.shape[-1]} output channels but {len(field_names)} field names {list(field_names)}")
    err = (y_pred[:, 0].float() - y_ref[:, 0].float()).abs()
    return {name: float(err[..., i].mean()) for i, name in enumerate(field_names)}


def _first_step_mae_or_error(y_pred: torch.Tensor, y_ref: torch.Tensor, field_names: Sequence[str]) -> dict[str, Any]:
    """``first_step_mae`` for the manifest; a diagnostic must not abort a finished rollout."""
    try:
        return first_step_mae(y_pred, y_ref, field_names)
    except Exception as exc:  # recorded and warned, outputs already saved
        _warn(f"first-step MAE not computed: {exc}")
        return {"error": str(exc)}


def is_well_format(path: str | Path) -> bool:
    """True for The Well-format HDF5 files (a ``t0_fields`` group)."""
    import h5py

    with h5py.File(path, "r") as handle:
        return "t0_fields" in handle


def run_well_rollout(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    num_rollout_steps: int | None = None,
    output_path: str | Path | None = None,
    device: str = "auto",
    seed: int = 0,
    shard_index: int = 0,
    num_shards: int = 1,
    skip_existing: bool = False,
    generate_visualization: bool = False,
    visualization_field: str | None = None,
    dry_run: bool = False,
    precision: str = "config",
) -> dict[str, Any]:
    """Roll out every trajectory under ``dataset_path`` (or this shard's share of them).

    Outputs ``ypred_<checkpoint>_sample_<NNNN>.npy`` / ``yref_...`` (float32, shape
    ``(1, T_out, *spatial, fields)``), where ``NNNN`` is the trajectory's index in the sorted
    file list (independent of sharding), plus a JSON manifest.

    ``precision``: ``config`` (default) autocasts as the run was trained (``trainer.amp_type``);
    ``fp32`` runs without autocast. On A100 with a bf16-trained Walrus checkpoint, fp32 measured
    ~5x faster per step (0.66 vs 3.46 s) with predictions differing by ~1e-4 (2026-11-22).
    """
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {shard_index} of {num_shards}")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise RuntimeError(
            "well rollout runs one process per GPU; use shard_index/num_shards (not a "
            "distributed launch) to split trajectories across GPUs"
        )
    plan = _prepare_plan(
        checkpoint_path=checkpoint_path,
        effective_config_path=effective_config_path,
        dataset_path=dataset_path,
        num_rollout_steps=num_rollout_steps,
        output_path=output_path,
    )
    _print_plan(plan)
    shard_files = [
        (index, path) for index, path in enumerate(plan.files) if index % num_shards == shard_index
    ]
    _log(f"shard {shard_index}/{num_shards}: {len(shard_files)} of {len(plan.files)} trajectories")
    if dry_run:
        _log("dry-run complete; model and checkpoint weights were not loaded")
        return {
            "dry_run": True,
            "output_path": str(plan.output_path),
            "num_files": len(plan.files),
            "shard_files": [str(path) for _, path in shard_files],
        }

    visualization_field = visualization_field or plan.variable_field_names[0]
    if generate_visualization and visualization_field not in plan.variable_field_names:
        raise ValueError(
            f"visualization field {visualization_field!r} is absent from "
            f"{list(plan.variable_field_names)}"
        )
    plan.output_path.mkdir(parents=True, exist_ok=True)
    _log(f"loading checkpoint on {device}")
    model_start = time.monotonic()
    engine = WellInference(plan, device=device, precision=precision)
    _log(f"model loaded in {time.monotonic() - model_start:.3f}s")
    _log(
        f"precision={precision}: autocast "
        + ("on, " + str(engine.amp_dtype).replace("torch.", "") if engine.amp_enabled else "off (fp32 with TF32 matmuls)")
    )
    checkpoint_label = _checkpoint_label(plan.checkpoint_path)
    settings = engine.settings()

    manifest_path = _manifest_path(plan.output_path, shard_index, num_shards)
    manifest: dict[str, Any] = {
        "format": "walrus-tusk well rollout v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_path": str(plan.checkpoint_path),
        "checkpoint_label": checkpoint_label,
        "effective_config_path": str(plan.effective_config_path),
        "dataset_path": str(plan.dataset_path),
        "num_trajectories_total": len(plan.files),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "num_rollout_steps": plan.num_rollout_steps,
        "input_steps": int(_inner(plan.first_dataset).n_steps_input),
        **settings,
        "base_seed": int(seed),
        "environment": _environment_info(),
        "samples": [],
    }

    def write_manifest() -> None:
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(manifest_path)

    artifacts: list[SampleArtifacts] = []
    total_start = time.monotonic()
    for sample_index, hdf5_path in shard_files:
        artifact_stem = f"{checkpoint_label}_sample_{sample_index:04d}"
        ypred_path = plan.output_path / f"ypred_{artifact_stem}.npy"
        yref_path = plan.output_path / f"yref_{artifact_stem}.npy"
        sample_seed = trajectory_seed(seed, hdf5_path.name)
        record: dict[str, Any] = {
            "sample_index": sample_index,
            "trajectory_file": str(hdf5_path),
            "seed": sample_seed,
            "ypred": ypred_path.name,
            "yref": yref_path.name,
        }
        if skip_existing and ypred_path.is_file() and yref_path.is_file():
            _log(f"sample {sample_index}: outputs exist, skipping")
            record["status"] = "skipped_existing"
            manifest["samples"].append(record)
            write_manifest()
            continue

        sample_start = time.monotonic()
        trajectory = engine.trajectory(sample_index, base_seed=seed)
        _log(
            f"sample {sample_index} ({hdf5_path.name}): {trajectory.rollout_frames} rollout frames, "
            f"seed {trajectory.seed}"
        )
        inputs = model_input_record(trajectory.batch, plan.field_to_index_map)
        _log(
            f"sample {sample_index} inputs: {inputs['input_channels']} channels {inputs['input_fields']}"
            f" (padded {inputs['padded_input_fields']}; constant fields {inputs['constant_input_fields']},"
            f" constant scalars {inputs['constant_input_scalars']})"
        )
        engine.seed(trajectory)
        y_pred, y_ref = engine.rollout(trajectory.batch)
        y_pred = engine.unpad(y_pred, trajectory)
        y_ref = engine.unpad(y_ref, trajectory)
        if y_pred.shape != y_ref.shape:
            raise RuntimeError(
                f"Prediction/reference shapes differ: {tuple(y_pred.shape)} != {tuple(y_ref.shape)}"
            )
        np.save(ypred_path, y_pred.detach().float().cpu().numpy())
        np.save(yref_path, y_ref.detach().float().cpu().numpy())
        video_path: Path | None = None
        if generate_visualization:
            from walrus_tusk.api import render_rollout_video

            video_path = plan.output_path / f"{artifact_stem}_{visualization_field}_comparison.mp4"
            render_rollout_video(
                ypred_path=ypred_path,
                yref_path=yref_path,
                output_path=video_path,
                channel_index=plan.variable_field_names.index(visualization_field),
            )
        artifacts.append(SampleArtifacts(ypred_path=ypred_path, yref_path=yref_path, video_path=video_path))
        record.update(
            {
                "status": "done",
                "trajectory_frames": trajectory.trajectory_frames,
                "rollout_steps": int(y_pred.shape[1]),
                "seconds": round(time.monotonic() - sample_start, 3),
                "model_inputs": inputs,
                "first_step_mae": _first_step_mae_or_error(y_pred, y_ref, plan.variable_field_names),
            }
        )
        manifest["samples"].append(record)
        write_manifest()
        _log(f"sample {sample_index} complete in {record['seconds']:.3f}s: {ypred_path.name}")
        del trajectory, y_pred, y_ref

    _log(f"well rollout complete: {len(artifacts)} sample(s) in {time.monotonic() - total_start:.3f}s")
    write_manifest()
    return {
        "dry_run": False,
        "output_path": str(plan.output_path),
        "manifest_path": str(manifest_path),
        "num_files": len(plan.files),
        "artifacts": artifacts,
    }

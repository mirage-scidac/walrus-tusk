from __future__ import annotations

import copy
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter
from walrus.trainer.checkpoints import CheckPointLoader

from walrus_tusk.core.dataset import FieldDatasetMetadata
from walrus_tusk.core.dataset_selector import PredictionSample
from walrus_tusk.core.artifacts import (
    find_manifest,
    resolve_manifest_artifact_path,
)
from walrus_tusk.core.rollout import RolloutResult, resolve_return_fields


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for walrus-tusk model bundles.") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {path}")
    return data


def _write_yaml(path: Path, payload: Any) -> None:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for walrus-tusk model bundles.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _checkpoint_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        return resolved
    if resolved.name == "full_checkpoint.pt":
        return resolved.parent
    raise ValueError(
        "checkpoint_path must be a Walrus checkpoint directory or full_checkpoint.pt"
    )


def _validate_checkpoint_dir(path: Path) -> None:
    metadata = path / "metadata.pt"
    if not metadata.exists():
        raise FileNotFoundError(f"Checkpoint directory is missing metadata.pt: {path}")
    if not (path / "full_checkpoint.pt").exists() and not (path / ".metadata").exists():
        raise FileNotFoundError(
            "Checkpoint directory must contain full_checkpoint.pt or DCP .metadata: "
            f"{path}"
        )


def _field_indices_from_config(cfg: DictConfig) -> torch.Tensor:
    field_to_index = cfg.get("data", {}).get("field_index_map_override")
    if not isinstance(field_to_index, dict):
        field_to_index = OmegaConf.to_container(field_to_index, resolve=True) if field_to_index is not None else None
    if not isinstance(field_to_index, dict) or not field_to_index:
        raise ValueError("Effective config data.field_index_map_override is required for predictor input.")
    names = [*_variable_field_names(cfg), *_constant_field_names(cfg)]
    return torch.tensor([int(field_to_index[name]) for name in names], dtype=torch.long)


def _names_from_effective_config(cfg: DictConfig, key: str) -> tuple[str, ...]:
    names = cfg.get("walrus_tusk", {}).get(key) or cfg.get("data", {}).get(key) or []
    if not names:
        return ()
    return tuple(str(name) for name in names)


def _variable_field_names(cfg: DictConfig) -> tuple[str, ...]:
    names = _names_from_effective_config(cfg, "variable_field_names")
    if not names:
        raise ValueError("Effective config must define walrus_tusk.variable_field_names or data.variable_field_names.")
    return names


def _constant_field_names(cfg: DictConfig) -> tuple[str, ...]:
    return _names_from_effective_config(cfg, "constant_field_names")


def _device_from_arg(device: str | torch.device | None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _boundary_conditions_from_metadata(metadata: Any) -> list[list[int]]:
    try:
        from the_well.data.datasets import BoundaryCondition
    except ModuleNotFoundError as exc:
        raise RuntimeError("the_well is required for Walrus predictor boundary conditions.") from exc
    names = getattr(metadata, "boundary_condition_types", None) or []
    if not names:
        names = ["OPEN"] * int(getattr(metadata, "n_spatial_dims", 0))
    return [
        [int(BoundaryCondition[str(name).upper()].value)] * 2
        for name in names
    ]


def _boundary_conditions_tensor(
    boundary_conditions: Any,
    *,
    batch_size: int,
    n_spatial_dims: int,
) -> torch.Tensor:
    bcs = torch.as_tensor(boundary_conditions, dtype=torch.long)
    if bcs.ndim == 0:
        bcs = bcs.reshape(1, 1).repeat(n_spatial_dims, 2)
    elif bcs.ndim == 1:
        if bcs.shape[0] == 1 and n_spatial_dims != 1:
            bcs = bcs.repeat(n_spatial_dims)
        bcs = bcs[:, None]
    if bcs.ndim == 2:
        bcs = bcs[None, ...].repeat(batch_size, 1, 1)
    if bcs.ndim != 3:
        raise ValueError(
            "boundary_conditions must have shape (n_spatial_dims,), "
            "(n_spatial_dims, 1), (n_spatial_dims, 2), or "
            "(batch_size, n_spatial_dims, 2)."
        )
    if bcs.shape[0] != batch_size:
        raise ValueError(
            "boundary_conditions batch dimension must match input_fields batch size: "
            f"{bcs.shape[0]} != {batch_size}"
        )
    if bcs.shape[1] != n_spatial_dims:
        raise ValueError(
            "boundary_conditions spatial dimension must match metadata.n_spatial_dims: "
            f"{bcs.shape[1]} != {n_spatial_dims}"
        )
    if bcs.shape[2] == 1:
        bcs = bcs.repeat(1, 1, 2)
    elif bcs.shape[2] != 2:
        raise ValueError(
            "boundary_conditions boundary-side dimension must be 1 or 2 "
            f"(got {bcs.shape[2]})."
        )
    return bcs


@dataclass(frozen=True)
class ModelBundle:
    root: Path
    checkpoint_path: Path
    manifest_path: Path
    effective_config_path: Path


def export_model_bundle(
    *,
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    copy_checkpoint: bool = True,
) -> ModelBundle:
    """Create a portable walrus-tusk model bundle for solver integration."""

    source_checkpoint = _checkpoint_dir(Path(checkpoint_path))
    _validate_checkpoint_dir(source_checkpoint)
    source_manifest = Path(manifest_path).expanduser().resolve()
    if not source_manifest.exists():
        raise FileNotFoundError(f"Manifest path does not exist: {source_manifest}")
    manifest = _load_yaml(source_manifest)
    manifest.setdefault("manifest_path", str(source_manifest))
    source_effective = resolve_manifest_artifact_path(
        manifest,
        manifest_path=source_manifest,
        path_keys=("effective_config", "effective_walrus_config", "walrus_config"),
        legacy_keys=("effective_config_path", "effective_walrus_config_path", "walrus_config_path"),
        default_filenames=("effective_config.yaml",),
    )

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target_checkpoint = root / "checkpoint"
    if copy_checkpoint:
        if target_checkpoint.exists():
            shutil.rmtree(target_checkpoint)
        shutil.copytree(source_checkpoint, target_checkpoint, symlinks=True)
    else:
        target_checkpoint = source_checkpoint

    target_manifest = root / "walrus_tusk_manifest.yaml"
    target_effective = root / "effective_config.yaml"
    shutil.copy2(source_effective, target_effective)

    target_schema = None
    try:
        schema_path = resolve_manifest_artifact_path(
            manifest,
            manifest_path=source_manifest,
            path_keys=("schema",),
            legacy_keys=("schema_path",),
        )
    except (ValueError, FileNotFoundError):
        schema_path = None
    if schema_path is not None:
        target_schema = root / "schema.yaml"
        shutil.copy2(schema_path, target_schema)

    bundled_manifest = dict(manifest)
    bundled_manifest["manifest_path"] = "walrus_tusk_manifest.yaml"
    bundled_manifest["artifact_layout_version"] = 1
    bundled_manifest["paths"] = {
        "effective_config": "effective_config.yaml",
        "effective_walrus_config": "effective_config.yaml",
        "walrus_config": "effective_config.yaml",
        "latest_checkpoint": "checkpoint" if copy_checkpoint else str(target_checkpoint),
    }
    bundled_manifest["effective_config_path"] = "effective_config.yaml"
    bundled_manifest["effective_walrus_config_path"] = "effective_config.yaml"
    bundled_manifest["walrus_config_path"] = "effective_config.yaml"
    bundled_manifest["latest_checkpoint_path"] = "checkpoint" if copy_checkpoint else str(target_checkpoint)
    if target_schema is not None:
        bundled_manifest["paths"]["schema"] = "schema.yaml"
        bundled_manifest["schema_path"] = "schema.yaml"
    _write_yaml(target_manifest, bundled_manifest)

    model_card = {
        "format": "walrus_tusk_model_bundle",
        "format_version": 1,
        "checkpoint_path": "checkpoint" if copy_checkpoint else str(target_checkpoint),
        "manifest_path": "walrus_tusk_manifest.yaml",
        "effective_config_path": "effective_config.yaml",
        "dataset_id": manifest.get("dataset_id"),
        "variable_field_names": manifest.get("variable_field_names"),
        "constant_field_names": manifest.get("constant_field_names"),
    }
    _write_yaml(root / "model_card.yaml", model_card)
    return ModelBundle(
        root=root,
        checkpoint_path=target_checkpoint,
        manifest_path=target_manifest,
        effective_config_path=target_effective,
    )


class WalrusPredictor:
    """Small inference wrapper around a saved Walrus checkpoint.

    The public surface is intentionally scikit-learn-like: load an object once,
    then call predict with raw tensors or a Walrus-format batch.
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        cfg: DictConfig,
        manifest: dict[str, Any],
        checkpoint_path: Path,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.manifest = manifest
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.formatter = ChannelsFirstWithTimeFormatter()
        revin_factory = instantiate(cfg.trainer.revin)
        self.revin = revin_factory(None, device)
        self.prediction_type = str(cfg.trainer.get("prediction_type", "delta"))
        self.model_epsilon = float(cfg.trainer.get("epsilon", 1e-5))
        self.max_rollout_steps = int(cfg.trainer.get("max_rollout_steps", 1))

    @classmethod
    def load_bundle(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = "auto",
    ) -> "WalrusPredictor":
        root = Path(path).expanduser().resolve()
        card = _load_yaml(root / "model_card.yaml")
        checkpoint_raw = card.get("checkpoint_path", "checkpoint")
        effective_raw = card.get("effective_config_path", "effective_config.yaml")
        manifest_raw = card.get("manifest_path", "walrus_tusk_manifest.yaml")
        checkpoint_path = Path(str(checkpoint_raw))
        if not checkpoint_path.is_absolute():
            checkpoint_path = root / checkpoint_path
        effective_config_path = Path(str(effective_raw))
        if not effective_config_path.is_absolute():
            effective_config_path = root / effective_config_path
        manifest_path = Path(str(manifest_raw))
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        return cls.load(
            checkpoint_path=checkpoint_path,
            manifest_path=manifest_path,
            effective_config_path=effective_config_path,
            device=device,
        )

    @classmethod
    def from_checkpoint(
        cls,
        *,
        checkpoint_path: str | Path,
        config_path: str | Path,
        manifest_path: str | Path | None = None,
        device: str | torch.device | None = "auto",
    ) -> "WalrusPredictor":
        """Load from a checkpoint directory and effective Walrus config.

        This is the convenience path for local training outputs. If no manifest is
        provided, walrus-tusk synthesizes the small metadata mapping needed by the
        predictor from the effective config.
        """

        ckpt_dir = _checkpoint_dir(Path(checkpoint_path))
        _validate_checkpoint_dir(ckpt_dir)
        cfg_path = Path(config_path).expanduser().resolve()
        cfg = OmegaConf.load(cfg_path)
        if not isinstance(cfg, DictConfig):
            raise ValueError(f"Expected Walrus DictConfig at {cfg_path}")
        if manifest_path is not None:
            resolved_manifest_path = Path(manifest_path).expanduser().resolve()
            manifest = _load_yaml(resolved_manifest_path)
            manifest["manifest_path"] = str(resolved_manifest_path)
        else:
            manifest = cls._manifest_from_config(cfg, cfg_path)
        device_obj = _device_from_arg(device)
        model = cls._instantiate_model(cfg, manifest)
        cls._load_weights(model=model, cfg=cfg, checkpoint_path=ckpt_dir, manifest=manifest)
        model.to(device_obj)
        model.eval()
        return cls(
            model=model,
            cfg=cfg,
            manifest=manifest,
            checkpoint_path=ckpt_dir,
            device=device_obj,
        )

    @classmethod
    def load(
        cls,
        *,
        checkpoint_path: str | Path,
        manifest_path: str | Path | None = None,
        effective_config_path: str | Path | None = None,
        device: str | torch.device | None = "auto",
    ) -> "WalrusPredictor":
        ckpt_dir = _checkpoint_dir(Path(checkpoint_path))
        _validate_checkpoint_dir(ckpt_dir)
        manifest_file = (
            Path(manifest_path).expanduser().resolve()
            if manifest_path is not None
            else find_manifest(ckpt_dir)
        )
        if manifest_file is None:
            raise ValueError("WalrusPredictor.load requires a manifest_path or checkpoint sidecar.")
        manifest = _load_yaml(manifest_file)
        manifest["manifest_path"] = str(manifest_file)
        if effective_config_path is not None:
            cfg_path = Path(effective_config_path).expanduser().resolve()
        else:
            cfg_path = resolve_manifest_artifact_path(
                manifest,
                manifest_path=manifest_file,
                path_keys=("effective_config", "effective_walrus_config", "walrus_config"),
                legacy_keys=("effective_config_path", "effective_walrus_config_path", "walrus_config_path"),
                default_filenames=("effective_config.yaml",),
            )
        cfg = OmegaConf.load(cfg_path)
        if not isinstance(cfg, DictConfig):
            raise ValueError(f"Expected Walrus DictConfig at {cfg_path}")
        device_obj = _device_from_arg(device)
        model = cls._instantiate_model(cfg, manifest)
        cls._load_weights(model=model, cfg=cfg, checkpoint_path=ckpt_dir, manifest=manifest)
        model.to(device_obj)
        model.eval()
        return cls(
            model=model,
            cfg=cfg,
            manifest=manifest,
            checkpoint_path=ckpt_dir,
            device=device_obj,
        )

    def export_bundle(
        self,
        *,
        output_dir: str | Path,
        copy_checkpoint: bool = True,
    ) -> ModelBundle:
        """Export this predictor's checkpoint/config metadata as a portable bundle."""

        effective_raw = self.manifest.get("effective_config_path") or self.manifest.get("walrus_config_path")
        if not isinstance(effective_raw, str) or not effective_raw:
            raise ValueError("Predictor manifest must include effective_config_path or walrus_config_path.")
        manifest_path_raw = self.manifest.get("manifest_path")
        if not isinstance(manifest_path_raw, str) or not manifest_path_raw:
            raise ValueError("Predictor manifest must include manifest_path to export a bundle.")
        return export_model_bundle(
            checkpoint_path=self.checkpoint_path,
            manifest_path=manifest_path_raw,
            output_dir=output_dir,
            copy_checkpoint=copy_checkpoint,
        )

    @staticmethod
    def _manifest_from_config(cfg: DictConfig, config_path: Path) -> dict[str, Any]:
        field_map = cfg.get("data", {}).get("field_index_map_override")
        if field_map is not None and not isinstance(field_map, dict):
            field_map = OmegaConf.to_container(field_map, resolve=True)
        if not isinstance(field_map, dict) or not field_map:
            raise ValueError(
                "WalrusPredictor.from_checkpoint without a manifest requires "
                "data.field_index_map_override in the effective config."
            )
        return {
            "artifact_layout_version": 1,
            "paths": {
                "effective_config": str(config_path),
                "walrus_config": str(config_path),
            },
            "effective_config_path": str(config_path),
            "walrus_config_path": str(config_path),
            "dataset_id": str(cfg.get("data", {}).get("wandb_data_name", "unknown_dataset")),
            "field_to_index_map": {str(k): int(v) for k, v in field_map.items()},
            "variable_field_names": list(_variable_field_names(cfg)),
            "constant_field_names": list(_constant_field_names(cfg)),
        }

    @staticmethod
    def _instantiate_model(cfg: DictConfig, manifest: dict[str, Any]) -> torch.nn.Module:
        field_map = manifest.get("field_to_index_map") or cfg.data.get("field_index_map_override")
        if not isinstance(field_map, dict) or not field_map:
            raise ValueError("Predictor requires field_to_index_map in manifest or config.")
        n_states = max(int(v) for v in field_map.values()) + 1
        model = instantiate(cfg.model, n_states=n_states)
        if hasattr(cfg, "finetuning_mods") and hasattr(model, "add_ft_options"):
            model.add_ft_options(cfg.finetuning_mods)
        return model

    @staticmethod
    def _load_weights(
        *,
        model: torch.nn.Module,
        cfg: DictConfig,
        checkpoint_path: Path,
        manifest: dict[str, Any],
    ) -> None:
        full_checkpoint = checkpoint_path / "full_checkpoint.pt"
        if full_checkpoint.exists():
            payload = torch.load(full_checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["app"]["model"], strict=True)
            return
        checkpointer = CheckPointLoader(
            save_dir=checkpoint_path.parent,
            load_checkpoint_path=checkpoint_path,
            prioritize_resume=False,
        )
        checkpointer.load(model, optimizer=None, local=False)

    def _metadata_from_inputs(
        self,
        input_fields: torch.Tensor,
        constant_fields: torch.Tensor | None,
        metadata: Any | None,
    ) -> Any:
        if metadata is not None:
            return metadata
        variable = _variable_field_names(self.cfg)
        constant = _constant_field_names(self.cfg)
        if not variable:
            raise ValueError("metadata is required when manifest has no variable_field_names.")
        spatial_resolution = tuple(int(v) for v in input_fields.shape[2:-1])
        n_spatial_dims = len(spatial_resolution)
        return FieldDatasetMetadata(
            dataset_name=str(self.manifest.get("dataset_id", self.cfg.data.wandb_data_name)),
            n_spatial_dims=n_spatial_dims,
            field_names={0: list(variable)},
            constant_field_names={0: list(constant)},
            scalar_names=[],
            constant_scalar_names=[],
            boundary_condition_types=["OPEN"] * n_spatial_dims,
            spatial_resolution=spatial_resolution,
        )

    def _batch_from_inputs(
        self,
        *,
        input_fields: Any,
        constant_fields: Any | None = None,
        n_steps: int,
        metadata: Any | None = None,
        field_indices: Any | None = None,
        boundary_conditions: Any | None = None,
    ) -> dict[str, Any]:
        x = torch.as_tensor(input_fields, dtype=torch.float32)
        if x.ndim < 4:
            raise ValueError("input_fields must have shape B T ... C")
        constants = (
            torch.as_tensor(constant_fields, dtype=torch.float32)
            if constant_fields is not None
            else None
        )
        meta = self._metadata_from_inputs(x, constants, metadata)
        n_spatial_dims = int(getattr(meta, "n_spatial_dims", len(x.shape[2:-1])))
        resolved_boundary_conditions = (
            boundary_conditions
            if boundary_conditions is not None
            else _boundary_conditions_from_metadata(meta)
        )
        output_shape = (x.shape[0], int(n_steps), *x.shape[2:])
        batch: dict[str, Any] = {
            "input_fields": x,
            "output_fields": torch.zeros(output_shape, dtype=x.dtype),
            "field_indices": (
                torch.as_tensor(field_indices, dtype=torch.long)
                if field_indices is not None
                else _field_indices_from_config(self.cfg)
            ),
            "boundary_conditions": _boundary_conditions_tensor(
                resolved_boundary_conditions,
                batch_size=int(x.shape[0]),
                n_spatial_dims=n_spatial_dims,
            ),
            "metadata": meta,
            "padded_field_mask": torch.ones(x.shape[-1], dtype=torch.bool),
        }
        if constants is not None:
            batch["constant_fields"] = constants
        return batch

    def predict(
        self,
        input_fields: Any | PredictionSample,
        constant_fields: Any | None = None,
        *,
        n_steps: int | None = None,
        return_fields: Iterable[str] | None = None,
        metadata: Any | None = None,
        field_indices: Any | None = None,
        boundary_conditions: Any | None = None,
    ) -> RolloutResult:
        if isinstance(input_fields, PredictionSample):
            sample = input_fields
            sample_input_fields, sample_constant_fields = self._inputs_from_sample(sample)
            result = self.predict(
                sample_input_fields,
                sample_constant_fields,
                n_steps=n_steps or sample.n_steps,
                return_fields=return_fields,
                metadata=self._metadata_from_sample(sample),
                field_indices=sample.field_indices,
                boundary_conditions=sample.boundary_conditions,
            )
            result.references = self._references_for_result(sample, result)
            result_metadata = {
                "sample_index": sample.sample_index,
                "sample_id": sample.sample_id,
                "n_steps": int(n_steps or sample.n_steps),
            }
            if sample.start_step is not None:
                result_metadata["start_step"] = int(sample.start_step)
            result.metadata = result_metadata
            return result
        if n_steps is None:
            raise ValueError("n_steps is required when predicting from raw input fields.")
        batch = self._batch_from_inputs(
            input_fields=input_fields,
            constant_fields=constant_fields,
            n_steps=n_steps,
            metadata=metadata,
            field_indices=field_indices,
            boundary_conditions=boundary_conditions,
        )
        return self.predict_batch(batch, n_steps=n_steps, return_fields=return_fields)

    def _inputs_from_sample(self, sample: PredictionSample) -> tuple[Any, Any | None]:
        variable_names = _variable_field_names(self.cfg)
        variable_indices = self._sample_channel_indices(
            available=sample.variable_field_names,
            requested=variable_names,
            kind="variable",
        )
        input_fields = sample.input_fields[..., variable_indices]

        constant_names = _constant_field_names(self.cfg)
        if not constant_names:
            return input_fields, None
        if sample.constant_fields is None:
            raise ValueError(
                "Prediction sample has no constant_fields, but the model config "
                f"requires constants: {constant_names}"
            )
        constant_indices = self._sample_channel_indices(
            available=sample.constant_field_names,
            requested=constant_names,
            kind="constant",
        )
        return input_fields, sample.constant_fields[..., constant_indices]

    @staticmethod
    def _sample_channel_indices(
        *,
        available: Iterable[str],
        requested: Iterable[str],
        kind: str,
    ) -> list[int]:
        available_names = tuple(str(name) for name in available)
        requested_names = tuple(str(name) for name in requested)
        missing = [name for name in requested_names if name not in available_names]
        if missing:
            raise ValueError(
                f"Prediction sample is missing {kind} fields required by the model: "
                f"{missing}. Available {kind} fields: {list(available_names)}"
        )
        return [available_names.index(name) for name in requested_names]

    def _metadata_from_sample(self, sample: PredictionSample) -> Any | None:
        if sample.metadata is None:
            return None
        variable_names = list(_variable_field_names(self.cfg))
        constant_names = list(_constant_field_names(self.cfg))
        if sample.metadata.field_names.get(0) != variable_names:
            return None
        if sample.metadata.constant_field_names.get(0) != constant_names:
            return None
        return sample.metadata

    @staticmethod
    def _references_for_result(
        sample: PredictionSample,
        result: RolloutResult,
    ) -> dict[str, Any] | None:
        if not sample.reference_fields or not result.fields:
            return sample.reference_fields
        return {
            name: sample.reference_fields[name]
            for name in result.fields
            if name in sample.reference_fields
        }

    def predict_batch(
        self,
        batch: dict[str, Any],
        *,
        n_steps: int | None = None,
        return_fields: Iterable[str] | None = None,
    ) -> RolloutResult:
        steps = int(n_steps or self.max_rollout_steps)
        if "output_fields" not in batch:
            x = batch["input_fields"]
            batch = dict(batch)
            output_shape = (x.shape[0], steps, *x.shape[2:])
            batch["output_fields"] = (
                torch.zeros(output_shape, dtype=x.dtype, device=x.device)
                if isinstance(x, torch.Tensor)
                else torch.zeros(output_shape, dtype=torch.float32)
            )
        with torch.inference_mode():
            y_pred = self._rollout_tensor(batch, steps)
        variable_names = _variable_field_names(self.cfg)
        fields_to_return = resolve_return_fields(return_fields, variable_field_names=variable_names)
        field_outputs: dict[str, Any] = {}
        for name in fields_to_return:
            if name not in variable_names:
                raise ValueError(f"Requested field {name!r} is not in variable_field_names.")
            field_outputs[name] = y_pred[..., variable_names.index(name)].detach().cpu()
        return RolloutResult(fields=field_outputs)

    def _rollout_tensor(self, batch: dict[str, Any], n_steps: int) -> torch.Tensor:
        model = self.model
        formatter = self.formatter
        metadata = batch["metadata"]
        moving_batch = {
            k: v.to(self.device, non_blocking=True)
            if isinstance(v, torch.Tensor) and k not in {"metadata", "boundary_conditions"}
            else v
            for k, v in copy.deepcopy(batch).items()
        }
        if "padded_field_mask" not in moving_batch:
            moving_batch["padded_field_mask"] = torch.ones(
                moving_batch["input_fields"].shape[-1],
                dtype=torch.bool,
                device=self.device,
            )
        train_rollout_limit = (
            int(moving_batch["input_fields"].shape[1])
            if getattr(model, "causal_in_time", False)
            else 1
        )
        rollout_steps = int(n_steps)
        y_preds: list[torch.Tensor] = []
        for i in range(train_rollout_limit - 1, rollout_steps):
            inputs, _ = formatter.process_input(moving_batch)
            inputs = list(inputs)
            normalization_stats = self.revin.compute_stats(
                inputs[0], metadata, epsilon=self.model_epsilon
            )
            normalized_inputs = inputs[:]
            normalized_inputs[0] = self.revin.normalize_stdmean(
                normalized_inputs[0], normalization_stats
            )
            y_pred = model(
                normalized_inputs[0],
                normalized_inputs[1],
                normalized_inputs[2].tolist()
                if hasattr(normalized_inputs[2], "tolist")
                else normalized_inputs[2],
                metadata=metadata,
            )
            if getattr(model, "causal_in_time", False):
                y_pred = y_pred[-1:]
            if self.prediction_type == "delta":
                y_pred = inputs[0][-y_pred.shape[0] :].float() + self.revin.denormalize_delta(
                    y_pred, normalization_stats
                )
            elif self.prediction_type == "full":
                y_pred = self.revin.denormalize_stdmean(y_pred, normalization_stats)
            else:
                raise ValueError(f"Invalid prediction_type: {self.prediction_type}")
            y_pred = formatter.process_output(y_pred, metadata)[
                ..., : moving_batch["output_fields"].shape[-1]
            ]
            mask = moving_batch["padded_field_mask"]
            if mask.shape[0] != y_pred.shape[-1]:
                mask = mask[: y_pred.shape[-1]]
            y_pred = y_pred.masked_fill(~mask, 0.0)
            if i != rollout_steps - 1:
                moving_batch["input_fields"] = torch.cat(
                    [moving_batch["input_fields"][:, 1:], y_pred[:, -1:]], dim=1
                )
            if getattr(model, "causal_in_time", False) and i == train_rollout_limit - 1:
                y_preds.append(y_pred)
            else:
                y_preds.append(y_pred[:, -1:])
        return torch.cat(y_preds, dim=1)

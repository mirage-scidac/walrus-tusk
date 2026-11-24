from __future__ import annotations

import json
import importlib.util
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np
import torch

from walrus_tusk.core.clean_rollout import (
    _checkpoint_identifier,
    _clip_sample,
    _configured_field_names,
    _input_steps_from_predictor,
    _prediction_horizon,
    discover_trajectory_files,
    well_format_without_layout_error,
)
from walrus_tusk.core.dataset_selector import DatasetSelector, PredictionSample
from walrus_tusk.core.predictor import WalrusPredictor


def _git_commit(path: Path) -> str | None:
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit or None


def _git_dirty(path: Path) -> bool | None:
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


def _package_provenance(module_name: str) -> dict[str, Any]:
    """Best-effort version and git state for an imported package."""

    from importlib import metadata as importlib_metadata

    info: dict[str, Any] = {"version": None, "git_commit": None, "git_dirty": None}
    distribution = module_name.replace("_", "-")
    for candidate in (distribution, module_name):
        try:
            info["version"] = importlib_metadata.version(candidate)
            break
        except importlib_metadata.PackageNotFoundError:
            continue
    spec = importlib.util.find_spec(module_name)
    if spec is not None and spec.origin:
        package_dir = Path(spec.origin).resolve().parent
        info["git_commit"] = _git_commit(package_dir)
        if info["git_commit"] is not None:
            info["git_dirty"] = _git_dirty(package_dir)
    return info


LATENT_SOURCE = "processor_output"
POOLING = "spatial_mean"
CustomMetric = Callable[..., Mapping[str, Any]]


def _default_log(message: str) -> None:
    print(f"[extract_latents] {message}", flush=True)


def _default_output_path(checkpoint_dir: Path, config_id: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if checkpoint_dir.parent.name == "checkpoints":
        return checkpoint_dir.parent.parent / "latents" / f"{config_id}_{stamp}.npz"
    return checkpoint_dir / f"{config_id}_latents_{stamp}.npz"


@dataclass
class _LatentRecorder:
    model: torch.nn.Module

    def __post_init__(self) -> None:
        blocks = getattr(self.model, "blocks", None)
        if blocks is None or len(blocks) < 1:
            raise ValueError(
                "Latent extraction requires model.blocks so processor_output can be "
                "captured before the decoder."
            )
        self._captures: list[torch.Tensor] = []
        self._handle: Any | None = None

    def __enter__(self) -> "_LatentRecorder":
        def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    "Processor block hook did not receive a tensor output; "
                    f"got {type(tensor)!r}."
                )
            self._captures.append(tensor.detach().cpu())

        self._handle = self.model.blocks[-1].register_forward_hook(hook)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def pooled_embeddings(self) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for tensor in self._captures:
            if tensor.ndim < 3:
                raise ValueError(
                    "Expected processor output shape T x B x C x spatial..., "
                    f"got {tuple(tensor.shape)}"
                )
            pooled = tensor.float()
            if pooled.ndim > 3:
                pooled = pooled.mean(dim=tuple(range(3, pooled.ndim)))
            # Match predictor rollout behavior: one emitted future timestep per
            # model call, using the last causal time slice when the block returns
            # a full input context window.
            last_step = pooled[-1]
            if last_step.shape[0] != 1:
                raise ValueError(
                    "Latent extraction currently expects one trajectory per "
                    f"inference sample; got batch size {last_step.shape[0]}."
                )
            vectors.append(last_step[0].numpy())
        if not vectors:
            raise RuntimeError(
                "No processor activations were captured. Confirm the model calls "
                "model.blocks during forward."
            )
        return np.stack(vectors, axis=0).astype(np.float32, copy=False)


def _load_sample(
    trajectory_path: Path,
    *,
    input_steps: int,
    variable_field_names: tuple[str, ...],
    constant_field_names: tuple[str, ...],
    layout_path: Path | None,
) -> PredictionSample:
    if layout_path is None:
        from walrus_tusk.core.well_rollout import is_well_format

        if is_well_format(trajectory_path):
            # The Well-format data is read by Walrus' own dataset (walrus_tusk.core.well_latents).
            raise well_format_without_layout_error(trajectory_path)

    selector = DatasetSelector.from_hdf5(trajectory_path, layout=layout_path)
    sample_count = selector.sample_count()
    if sample_count != 1:
        raise ValueError(
            f"Expected exactly one trajectory in {trajectory_path}, found {sample_count}"
        )
    return selector.select(index=0, input_steps=input_steps, n_steps=None)


def _field_summary(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 2:
        raise ValueError(f"Expected field values with batch/time axes, got {array.shape}")
    if array.shape[0] != 1:
        raise ValueError(f"Expected one trajectory per sample, got batch {array.shape[0]}")
    per_timestep = array[0]
    reduce_axes = tuple(range(1, per_timestep.ndim))
    if not reduce_axes:
        return per_timestep, per_timestep
    return (
        np.nanmean(per_timestep, axis=reduce_axes).astype(np.float32, copy=False),
        np.nanmax(per_timestep, axis=reduce_axes).astype(np.float32, copy=False),
    )


def _constant_summary(
    sample: PredictionSample,
    constant_field_names: tuple[str, ...],
    steps: int,
) -> dict[str, np.ndarray]:
    if sample.constant_fields is None or not constant_field_names:
        return {}
    constants = np.asarray(sample.constant_fields, dtype=np.float32)
    if constants.ndim < 2 or constants.shape[0] != 1:
        return {}
    summaries: dict[str, np.ndarray] = {}
    for idx, name in enumerate(constant_field_names):
        if idx >= constants.shape[-1]:
            continue
        value = np.float32(np.nanmean(constants[0, ..., idx]))
        summaries[f"{name}_mean"] = np.full(steps, value, dtype=np.float32)
    return summaries


def _physical_summaries(
    sample: PredictionSample,
    *,
    variable_field_names: tuple[str, ...],
    constant_field_names: tuple[str, ...],
    steps: int,
) -> dict[str, np.ndarray]:
    summaries: dict[str, np.ndarray] = {}
    if sample.reference_fields:
        for name, values in sample.reference_fields.items():
            field_mean, field_max = _field_summary(values[:, :steps])
            summaries[f"{name}_mean"] = field_mean
            summaries[f"{name}_max"] = field_max
    summaries.update(
        _constant_summary(
            sample,
            constant_field_names=constant_field_names,
            steps=steps,
        )
    )
    return summaries


def _prediction_error_summaries(
    predicted_fields: dict[str, Any] | None,
    reference_fields: dict[str, np.ndarray] | None,
    *,
    steps: int,
) -> dict[str, np.ndarray]:
    if not predicted_fields or not reference_fields:
        return {}
    summaries: dict[str, np.ndarray] = {}
    for name, predicted in predicted_fields.items():
        if name not in reference_fields:
            continue
        pred = np.asarray(predicted, dtype=np.float32)[:, :steps]
        ref = np.asarray(reference_fields[name], dtype=np.float32)[:, :steps]
        if pred.shape != ref.shape or pred.ndim < 2:
            continue
        error = pred - ref
        reduce_axes = tuple(range(2, error.ndim))
        abs_error = np.abs(error)
        if reduce_axes:
            mae = np.nanmean(abs_error, axis=reduce_axes)
            max_abs = np.nanmax(abs_error, axis=reduce_axes)
            rmse = np.sqrt(np.nanmean(error * error, axis=reduce_axes))
        else:
            mae = abs_error
            max_abs = abs_error
            rmse = abs_error
        summaries[f"{name}_mae"] = mae[0].astype(np.float32, copy=False)
        summaries[f"{name}_max_abs_error"] = max_abs[0].astype(np.float32, copy=False)
        summaries[f"{name}_rmse"] = rmse[0].astype(np.float32, copy=False)
    return summaries


def _load_custom_metric(spec: str) -> tuple[str, CustomMetric]:
    if ":" not in spec:
        raise ValueError(
            "Custom metric specs must have the form /path/to/file.py:callable_name"
        )
    path_raw, attr = spec.rsplit(":", 1)
    path = Path(path_raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Custom metric file does not exist: {path}")
    module_name = f"walrus_tusk_custom_metric_{abs(hash((str(path), attr)))}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Could not import custom metric module from {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    metric = getattr(module, attr, None)
    if not callable(metric):
        raise TypeError(f"Custom metric {attr!r} in {path} is not callable")
    return spec, metric


def _normalize_custom_metric_values(
    raw: Mapping[str, Any],
    *,
    steps: int,
    spec: str,
) -> dict[str, np.ndarray]:
    summaries: dict[str, np.ndarray] = {}
    for name, values in raw.items():
        if not name:
            raise ValueError(f"Custom metric {spec} returned an empty column name")
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 0:
            array = np.full(steps, np.float32(array), dtype=np.float32)
        array = np.squeeze(array)
        if array.ndim != 1 or array.shape[0] != steps:
            raise ValueError(
                f"Custom metric {spec} column {name!r} must be scalar or length {steps}; "
                f"got shape {array.shape}"
            )
        summaries[str(name)] = array.astype(np.float32, copy=False)
    return summaries


def _custom_metric_summaries(
    custom_metrics: list[tuple[str, CustomMetric]],
    *,
    predicted_fields: dict[str, Any] | None,
    reference_fields: dict[str, np.ndarray] | None,
    sample: PredictionSample,
    steps: int,
    trajectory_path: Path,
) -> dict[str, np.ndarray]:
    summaries: dict[str, np.ndarray] = {}
    if not custom_metrics:
        return summaries
    for spec, metric in custom_metrics:
        raw = metric(
            predicted_fields=predicted_fields or {},
            reference_fields=reference_fields or {},
            sample=sample,
            steps=steps,
            trajectory_path=trajectory_path,
        )
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"Custom metric {spec} must return a mapping of column names to values"
            )
        normalized = _normalize_custom_metric_values(raw, steps=steps, spec=spec)
        overlap = set(summaries).intersection(normalized)
        if overlap:
            raise ValueError(
                f"Custom metric {spec} returned duplicate columns: {sorted(overlap)}"
            )
        summaries.update(normalized)
    return summaries


def _append_rows(
    rows: dict[str, list[Any]],
    *,
    trajectory_id: str,
    trajectory_path: Path,
    sample_index: int,
    start_step: int,
    embeddings: np.ndarray,
    summaries: dict[str, np.ndarray],
    embedding_kind: str = "autoregressive",
) -> None:
    steps = int(embeddings.shape[0])
    existing_rows = len(rows["embedding"])
    for key in summaries:
        if key not in rows:
            rows[key] = [np.nan] * existing_rows
    for i in range(steps):
        rows["trajectory_id"].append(trajectory_id)
        rows["trajectory_path"].append(str(trajectory_path))
        rows["sample_index"].append(sample_index)
        rows["timestep"].append(start_step + 1 + i)
        rows["embedding_kind"].append(embedding_kind)
        rows["embedding"].append(embeddings[i])
        for key in rows:
            if key not in {
                "trajectory_id",
                "trajectory_path",
                "sample_index",
                "timestep",
                "embedding_kind",
                "embedding",
            } and key not in summaries:
                rows[key].append(np.nan)
        for key, values in summaries.items():
            rows[key].append(float(values[i]))


def _rectangularize(rows: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    count = len(rows["embedding"])
    if count == 0:
        raise RuntimeError("No latent rows were extracted.")
    payload: dict[str, np.ndarray] = {
        "trajectory_id": np.asarray(rows["trajectory_id"], dtype=str),
        "trajectory_path": np.asarray(rows["trajectory_path"], dtype=str),
        "sample_index": np.asarray(rows["sample_index"], dtype=np.int64),
        "timestep": np.asarray(rows["timestep"], dtype=np.int64),
        "embedding_kind": np.asarray(
            rows.get("embedding_kind", ["autoregressive"] * count),
            dtype=str,
        ),
        "embedding": np.stack(rows["embedding"], axis=0).astype(np.float32, copy=False),
    }
    for key, values in rows.items():
        if key in payload:
            continue
        if len(values) != count:
            padded = np.full(count, np.nan, dtype=np.float32)
            padded[: len(values)] = np.asarray(values, dtype=np.float32)
            payload[key] = padded
        else:
            payload[key] = np.asarray(values, dtype=np.float32)
    return payload


def _initial_rows() -> dict[str, list[Any]]:
    return {
        "trajectory_id": [],
        "trajectory_path": [],
        "sample_index": [],
        "timestep": [],
        "embedding_kind": [],
        "embedding": [],
    }


def _rows_from_payload(payload: Mapping[str, Any]) -> dict[str, list[Any]]:
    if "embedding" not in payload:
        raise ValueError("Cannot resume latent extraction: existing file has no embedding.")
    row_count = int(np.asarray(payload["embedding"]).shape[0])
    rows = _initial_rows()
    for key in rows:
        if key == "embedding":
            rows[key] = [
                np.asarray(value, dtype=np.float32)
                for value in np.asarray(payload[key], dtype=np.float32)
            ]
        elif key in payload:
            rows[key] = np.asarray(payload[key]).tolist()
        elif key == "embedding_kind":
            rows[key] = ["autoregressive"] * row_count
        else:
            raise ValueError(
                f"Cannot resume latent extraction: existing file is missing {key!r}."
            )
    for key, values in payload.items():
        if key in rows or key == "metadata_json":
            continue
        array = np.asarray(values)
        if array.shape[:1] == (row_count,):
            rows[key] = array.tolist()
    return rows


def _load_existing_rows(path: Path) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        metadata = _load_existing_metadata(payload)
        rows = _rows_from_payload({name: payload[name] for name in payload.files})
    return rows, metadata


def _load_existing_metadata(payload: Any) -> dict[str, Any]:
    if "metadata_json" not in payload.files:
        return {}
    raw = payload["metadata_json"]
    text = str(raw.item() if hasattr(raw, "item") else raw)
    loaded = json.loads(text)
    return loaded if isinstance(loaded, dict) else {}


# Inference settings that change the latents; a resume must not mix them within one file.
RESUME_ROLLOUT_SETTINGS = ("precision", "amp_enabled", "amp_dtype", "checkpoint")


def _rollout_settings_mismatches(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> list[str]:
    """Keys ``rollout_settings.<k>`` whose values differ between an existing output and this run."""

    old = existing.get("rollout_settings")
    if not isinstance(old, Mapping):
        return []
    new = expected.get("rollout_settings")
    new = new if isinstance(new, Mapping) else {}
    return [
        f"rollout_settings.{key}"
        for key in RESUME_ROLLOUT_SETTINGS
        if key in old and old.get(key) != new.get(key)
    ]


def _lookup(metadata: Mapping[str, Any], dotted_key: str) -> Any:
    value: Any = metadata
    for part in dotted_key.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    return value


def _validate_resume_metadata(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    if not existing:
        return
    checks = (
        "format",
        "config_id",
        "checkpoint_path",
        "effective_config_path",
        "dataset_path",
        "latent_source",
        "pooling",
        "input_steps",
        "variable_field_names",
        "constant_field_names",
        "custom_metrics",
        "include_teacher_forced",
        "num_rollout_steps",
        "base_seed",
    )
    mismatches = [
        key
        for key in checks
        if key in existing and existing[key] != expected.get(key)
    ]
    mismatches += _rollout_settings_mismatches(existing, expected)
    if mismatches:
        details = ", ".join(
            f"{key}: existing={_lookup(existing, key)!r}, current={_lookup(expected, key)!r}"
            for key in mismatches
        )
        raise ValueError(
            "Cannot resume latent extraction because the existing output metadata "
            f"does not match this run ({details}). Use a different --output-path "
            "or pass --no-resume to overwrite."
        )


def _save_latent_rows(
    output_path: Path,
    rows: dict[str, list[Any]],
    *,
    metadata: Mapping[str, Any],
    is_partial: bool,
) -> dict[str, Any]:
    payload = _rectangularize(rows)
    saved_metadata = dict(metadata)
    saved_metadata.update(
        {
            "num_rows": int(payload["embedding"].shape[0]),
            "embedding_dim": int(payload["embedding"].shape[1]),
            "completed_trajectories": len(set(payload["trajectory_path"].tolist())),
            "is_partial": is_partial,
        }
    )
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp.npz")
    np.savez_compressed(
        tmp_path,
        **payload,
        metadata_json=np.asarray(json.dumps(saved_metadata, sort_keys=True)),
    )
    tmp_path.replace(output_path)
    return saved_metadata


def _stack_reference_fields(
    sample: PredictionSample,
    *,
    variable_field_names: tuple[str, ...],
    steps: int,
) -> np.ndarray:
    if not sample.reference_fields:
        raise ValueError("Teacher-forced extraction requires reference fields.")
    missing = [
        name for name in variable_field_names if name not in sample.reference_fields
    ]
    if missing:
        raise ValueError(
            f"Teacher-forced extraction is missing reference fields: {missing}"
        )
    return np.stack(
        [
            np.asarray(sample.reference_fields[name], dtype=np.float32)[:, :steps]
            for name in variable_field_names
        ],
        axis=-1,
    )


def _extract_teacher_forced_embeddings(
    predictor: WalrusPredictor,
    sample: PredictionSample,
    *,
    variable_field_names: tuple[str, ...],
    input_steps: int,
    steps: int,
) -> np.ndarray:
    references = _stack_reference_fields(
        sample,
        variable_field_names=variable_field_names,
        steps=steps,
    )
    full_fields = np.concatenate(
        [np.asarray(sample.input_fields, dtype=np.float32), references],
        axis=1,
    )
    vectors: list[np.ndarray] = []
    for step in range(steps):
        window = full_fields[:, step : step + input_steps]
        step_references = {
            name: np.asarray(values, dtype=np.float32)[:, step : step + 1]
            for name, values in (sample.reference_fields or {}).items()
        }
        teacher_sample = replace(
            sample,
            input_fields=window,
            n_steps=1,
            reference_fields=step_references,
            start_step=(
                int(sample.start_step)
                if sample.start_step is not None
                else input_steps - 1
            )
            + step,
        )
        horizon = _prediction_horizon(
            predictor,
            future_steps=1,
            input_steps=input_steps,
        )
        with _LatentRecorder(predictor.model) as recorder:
            predictor.predict(teacher_sample, n_steps=horizon)
        embeddings = recorder.pooled_embeddings()
        if embeddings.shape[0] != 1:
            raise RuntimeError(
                f"Expected one teacher-forced embedding, captured {embeddings.shape[0]}"
            )
        vectors.append(embeddings[0])
    return np.stack(vectors, axis=0).astype(np.float32, copy=False)


def extract_latents(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    output_path: str | Path | None = None,
    config_id: str | None = None,
    num_rollout_steps: int | None = None,
    input_steps: int | None = None,
    device: str = "auto",
    layout_path: str | Path | None = None,
    max_trajectories: int | None = None,
    custom_metrics: Iterable[str] | None = None,
    include_teacher_forced: bool = True,
    save_every_trajectories: int = 5,
    resume: bool = True,
    log: Callable[[str], None] | None = None,
    seed: int = 0,
    precision: str = "config",
) -> dict[str, Any]:
    """Extract spatial-mean pooled processor latents for validation trajectories.

    The Well-format data (no ``layout_path``) goes through Walrus' own dataset and rollout loop
    (``walrus_tusk.core.well_latents.extract_latents_well``; ``seed`` and ``precision`` apply
    there). Custom HDF5 layouts use the generic ``DatasetSelector`` reader below.
    """
    if layout_path is None:
        from walrus_tusk.core.well_rollout import is_well_format

        well_files = discover_trajectory_files(dataset_path)
        if well_files and is_well_format(well_files[0]):
            from walrus_tusk.core.well_latents import extract_latents_well

            return extract_latents_well(
                checkpoint_path=checkpoint_path,
                effective_config_path=effective_config_path,
                dataset_path=dataset_path,
                output_path=output_path,
                config_id=config_id,
                num_rollout_steps=num_rollout_steps,
                input_steps=input_steps,
                device=device,
                max_trajectories=max_trajectories,
                custom_metrics=custom_metrics,
                include_teacher_forced=include_teacher_forced,
                save_every_trajectories=save_every_trajectories,
                resume=resume,
                seed=seed,
                precision=precision,
                log=log,
            )

    started_at = perf_counter()
    log_fn = log or _default_log
    checkpoint_dir, checkpoint_id = _checkpoint_identifier(checkpoint_path)
    resolved_config_id = config_id or checkpoint_id
    config_path = Path(effective_config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Effective config does not exist: {config_path}")
    if num_rollout_steps is not None and num_rollout_steps < 1:
        raise ValueError("num_rollout_steps must be >= 1 when provided")
    if input_steps is not None and input_steps < 1:
        raise ValueError("input_steps must be >= 1 when provided")
    if max_trajectories is not None and max_trajectories < 1:
        raise ValueError("max_trajectories must be >= 1 when provided")
    if save_every_trajectories < 1:
        raise ValueError("save_every_trajectories must be >= 1")

    trajectory_files = discover_trajectory_files(dataset_path)
    if max_trajectories is not None:
        trajectory_files = trajectory_files[:max_trajectories]
    resolved_layout_path = (
        Path(layout_path).expanduser().resolve() if layout_path is not None else None
    )
    if resolved_layout_path is not None and not resolved_layout_path.is_file():
        raise FileNotFoundError(f"HDF5 layout does not exist: {resolved_layout_path}")
    resolved_output_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(checkpoint_dir, resolved_config_id)
    )
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)

    log_fn(f"Loading checkpoint {checkpoint_dir} on {device}")
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=config_path,
        device=device,
    )
    resolved_input_steps = input_steps or _input_steps_from_predictor(predictor)
    variable_field_names = _configured_field_names(
        predictor,
        "variable_field_names",
    )
    constant_field_names = _configured_field_names(
        predictor,
        "constant_field_names",
    )
    loaded_custom_metrics = [
        _load_custom_metric(spec) for spec in (custom_metrics or [])
    ]

    metadata = {
        "format": "walrus_tusk_latent_embeddings_npz",
        "format_version": 1,
        "config_id": resolved_config_id,
        "checkpoint_path": str(checkpoint_dir),
        "effective_config_path": str(config_path),
        "dataset_path": str(Path(dataset_path).expanduser().resolve()),
        "latent_source": LATENT_SOURCE,
        "pooling": POOLING,
        "input_steps": resolved_input_steps,
        "num_trajectories": len(trajectory_files),
        "variable_field_names": list(variable_field_names),
        "constant_field_names": list(constant_field_names),
        "custom_metrics": [spec for spec, _metric in loaded_custom_metrics],
        "include_teacher_forced": include_teacher_forced,
        "save_every_trajectories": save_every_trajectories,
        "provenance": {
            "walrus_tusk": _package_provenance("walrus_tusk"),
            "walrus": _package_provenance("walrus"),
        },
    }
    rows = _initial_rows()
    existing_metadata: dict[str, Any] = {}
    skipped_trajectories = 0
    extracted_trajectories = 0
    if resume and resolved_output_path.is_file():
        rows, existing_metadata = _load_existing_rows(resolved_output_path)
        _validate_resume_metadata(existing_metadata, metadata)
        skipped_trajectories = len(set(str(path) for path in rows["trajectory_path"]))
        log_fn(
            f"Resuming from {resolved_output_path}: "
            f"{len(rows['embedding'])} existing rows across "
            f"{skipped_trajectories} completed trajectories"
        )
    completed_paths = set(str(path) for path in rows["trajectory_path"])
    trajectories_since_save = 0
    for sample_number, trajectory_path in enumerate(trajectory_files):
        if str(trajectory_path) in completed_paths:
            log_fn(
                f"Skipping already extracted trajectory {trajectory_path.name} "
                f"({sample_number + 1}/{len(trajectory_files)})"
            )
            continue
        sample = _load_sample(
            trajectory_path,
            input_steps=resolved_input_steps,
            variable_field_names=variable_field_names,
            constant_field_names=constant_field_names,
            layout_path=resolved_layout_path,
        )
        actual_steps = (
            sample.n_steps
            if num_rollout_steps is None
            else min(num_rollout_steps, sample.n_steps)
        )
        sample = _clip_sample(sample, actual_steps)
        predictor_horizon = _prediction_horizon(
            predictor,
            future_steps=actual_steps,
            input_steps=resolved_input_steps,
        )
        log_fn(
            f"Extracting {actual_steps} latent steps from "
            f"{trajectory_path.name} ({sample_number + 1}/{len(trajectory_files)})"
        )
        with _LatentRecorder(predictor.model) as recorder:
            result = predictor.predict(sample, n_steps=predictor_horizon)
        embeddings = recorder.pooled_embeddings()
        if embeddings.shape[0] != actual_steps:
            raise RuntimeError(
                f"Expected {actual_steps} embeddings for {trajectory_path}, "
                f"captured {embeddings.shape[0]}"
            )
        teacher_embeddings = None
        paired_latent_l2 = None
        if include_teacher_forced:
            teacher_embeddings = _extract_teacher_forced_embeddings(
                predictor,
                sample,
                variable_field_names=variable_field_names,
                input_steps=resolved_input_steps,
                steps=actual_steps,
            )
            paired_latent_l2 = np.linalg.norm(
                embeddings - teacher_embeddings,
                axis=1,
            ).astype(np.float32, copy=False)
        summaries = _physical_summaries(
            sample,
            variable_field_names=variable_field_names,
            constant_field_names=constant_field_names,
            steps=actual_steps,
        )
        summaries.update(
            _prediction_error_summaries(
                result.fields,
                sample.reference_fields,
                steps=actual_steps,
            )
        )
        custom_summaries = _custom_metric_summaries(
            loaded_custom_metrics,
            predicted_fields=result.fields,
            reference_fields=sample.reference_fields,
            sample=sample,
            steps=actual_steps,
            trajectory_path=trajectory_path,
        )
        overlap = set(summaries).intersection(custom_summaries)
        if overlap:
            raise ValueError(
                "Custom metrics returned columns that already exist: "
                f"{sorted(overlap)}. Choose distinct output column names."
            )
        summaries.update(custom_summaries)
        if paired_latent_l2 is not None:
            summaries["paired_latent_l2"] = paired_latent_l2
            summaries["latent_l2_to_teacher"] = paired_latent_l2
        trajectory_id = sample.sample_id or trajectory_path.stem
        start_step = int(
            sample.start_step
            if sample.start_step is not None
            else resolved_input_steps - 1
        )
        _append_rows(
            rows,
            trajectory_id=trajectory_id,
            trajectory_path=trajectory_path,
            sample_index=(
                sample_number
                if sample.sample_index is None
                else int(sample.sample_index)
            ),
            start_step=start_step,
            embeddings=embeddings,
            summaries=summaries,
            embedding_kind="autoregressive",
        )
        if teacher_embeddings is not None and paired_latent_l2 is not None:
            teacher_summaries = dict(summaries)
            teacher_summaries["paired_latent_l2"] = paired_latent_l2
            teacher_summaries["latent_l2_to_teacher"] = np.zeros(
                actual_steps,
                dtype=np.float32,
            )
            _append_rows(
                rows,
                trajectory_id=trajectory_id,
                trajectory_path=trajectory_path,
                sample_index=(
                    sample_number
                    if sample.sample_index is None
                    else int(sample.sample_index)
                ),
                start_step=start_step,
                embeddings=teacher_embeddings,
                summaries=teacher_summaries,
                embedding_kind="teacher_forced",
            )
        completed_paths.add(str(trajectory_path))
        extracted_trajectories += 1
        trajectories_since_save += 1
        if trajectories_since_save >= save_every_trajectories:
            checkpoint_metadata = _save_latent_rows(
                resolved_output_path,
                rows,
                metadata=metadata,
                is_partial=True,
            )
            trajectories_since_save = 0
            log_fn(
                f"Saved partial latent file with "
                f"{checkpoint_metadata['completed_trajectories']} completed "
                f"trajectories and {checkpoint_metadata['num_rows']} rows"
            )

    metadata = _save_latent_rows(
        resolved_output_path,
        rows,
        metadata=metadata,
        is_partial=False,
    )
    log_fn(
        f"Saved {metadata['num_rows']} latent rows to {resolved_output_path} "
        f"in {perf_counter() - started_at:.2f}s"
    )
    return {
        "output_path": str(resolved_output_path),
        "config_id": resolved_config_id,
        "num_rows": metadata["num_rows"],
        "embedding_dim": metadata["embedding_dim"],
        "num_trajectories": metadata["num_trajectories"],
        "completed_trajectories": metadata["completed_trajectories"],
        "extracted_trajectories": extracted_trajectories,
        "skipped_trajectories": skipped_trajectories,
        "resumed": bool(existing_metadata),
        "latent_source": LATENT_SOURCE,
        "pooling": POOLING,
    }

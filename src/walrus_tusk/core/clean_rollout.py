from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np

from walrus_tusk.api import render_rollout_video
from walrus_tusk.core.checkpoints import normalize_checkpoint_path
from walrus_tusk.core.dataset import FieldDatasetMetadata
from walrus_tusk.core.dataset_selector import DatasetSelector, PredictionSample
from walrus_tusk.core.predictor import WalrusPredictor


def _default_log(message: str) -> None:
    print(f"[clean_rollout] {message}", flush=True)


def _log_timing(
    log: Callable[[str], None],
    event: str,
    *,
    run_started_at: float,
    phase_started_at: float | None = None,
    frames: int | None = None,
) -> None:
    current = perf_counter()
    parts = [
        f"[timing] wall_clock={datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"event={event}",
    ]
    if phase_started_at is not None:
        parts.append(f"elapsed={current - phase_started_at:.3f}s")
    parts.append(f"total_elapsed={current - run_started_at:.3f}s")
    if frames is not None:
        parts.append(f"rollout_frames={frames}")
    log(" | ".join(parts))


def discover_trajectory_files(data_path: str | Path) -> list[Path]:
    """Return one HDF5 file per trajectory in deterministic order."""

    source = Path(data_path).expanduser().resolve()
    if source.is_file():
        if source.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError(f"Trajectory file must end in .h5 or .hdf5: {source}")
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Trajectory data path does not exist: {source}")

    files = sorted(
        path.resolve()
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not files:
        raise FileNotFoundError(f"No .h5 or .hdf5 trajectory files found under: {source}")
    return files


def _checkpoint_identifier(checkpoint_path: str | Path) -> tuple[Path, str]:
    checkpoint_dir = normalize_checkpoint_path(checkpoint_path)
    return checkpoint_dir, checkpoint_dir.name


def _default_output_path(checkpoint_dir: Path, *, timestamp: datetime | None = None) -> Path:
    if checkpoint_dir.parent.name != "checkpoints":
        raise ValueError(
            "Cannot infer the rollout output path because the checkpoint is not under "
            "a checkpoints directory. Provide output_path explicitly."
        )
    stamp = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return checkpoint_dir.parent.parent / f"rollout_{stamp}"


def _input_steps_from_predictor(predictor: WalrusPredictor) -> int:
    raw_steps = predictor.cfg.get("data", {}).get("module_parameters", {}).get("n_steps_input")
    if raw_steps is None:
        raise ValueError(
            "Effective config must define data.module_parameters.n_steps_input, "
            "or input_steps must be provided explicitly."
        )
    steps = int(raw_steps)
    if steps < 1:
        raise ValueError("data.module_parameters.n_steps_input must be >= 1")
    return steps


def _clip_sample(sample: PredictionSample, n_steps: int) -> PredictionSample:
    references = sample.reference_fields
    if references is not None:
        references = {
            name: values[:, :n_steps]
            for name, values in references.items()
        }
    return replace(sample, n_steps=n_steps, reference_fields=references)


def _uses_grouped_well_layout(path: Path) -> bool:
    try:
        import h5py  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("h5py is required for HDF5 rollout inference") from exc

    with h5py.File(path, "r") as handle:
        return "t0_fields" in handle


def _configured_field_names(
    predictor: WalrusPredictor,
    key: str,
) -> tuple[str, ...]:
    names = (
        predictor.cfg.get("walrus_tusk", {}).get(key)
        or predictor.cfg.get("data", {}).get(key)
        or []
    )
    return tuple(str(name) for name in names)


_VECTOR_COMPONENT_INDEX = {"x": 0, "y": 1, "z": 2}


def _vector_component(name: str) -> tuple[str, int] | None:
    """Split a ``<base>_<x|y|z>`` field name into (base, component index)."""

    base, sep, axis = name.rpartition("_")
    if not sep or not base or axis not in _VECTOR_COMPONENT_INDEX:
        return None
    return base, _VECTOR_COMPONENT_INDEX[axis]


def _select_grouped_well_sample(
    path: Path,
    *,
    input_steps: int,
    variable_field_names: tuple[str, ...],
    constant_field_names: tuple[str, ...],
) -> PredictionSample:
    """Read configured fields from a grouped Well HDF5 file."""

    try:
        import h5py  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("h5py is required for HDF5 rollout inference") from exc

    if not variable_field_names:
        raise ValueError("Effective config must define at least one variable field")

    with h5py.File(path, "r") as handle:
        variable_arrays: dict[str, np.ndarray] = {}
        missing_variables: list[str] = []
        for name in variable_field_names:
            scalar_path = f"t0_fields/{name}"
            if scalar_path in handle:
                variable_arrays[name] = np.asarray(
                    handle[scalar_path],
                    dtype=np.float32,
                )
                continue
            split = _vector_component(name)
            if split is not None and f"t1_fields/{split[0]}" in handle:
                base, component = split
                vector = np.asarray(handle[f"t1_fields/{base}"], dtype=np.float32)
                if vector.ndim != 5 or vector.shape[-1] <= component:
                    raise ValueError(
                        f"Expected /t1_fields/{base} shape (1, time, x, y, components) "
                        f"with at least {component + 1} components for {name!r}, got "
                        f"{vector.shape} in {path}"
                    )
                variable_arrays[name] = vector[..., component]
                continue
            missing_variables.append(name)

        missing_constants = [
            name for name in constant_field_names if name not in handle.attrs
        ]
        if missing_variables or missing_constants:
            available_t0 = list(handle.get("t0_fields", {}).keys())
            available_t1 = list(handle.get("t1_fields", {}).keys())
            raise ValueError(
                f"Grouped HDF5 file {path} is missing configured fields. "
                f"Missing variables: {missing_variables}; missing constants: "
                f"{missing_constants}; available t0 fields: {available_t0}; "
                f"available t1 fields: {available_t1}; root attributes: "
                f"{list(handle.attrs.keys())}"
            )
        constant_values = {
            name: np.asarray(handle.attrs[name]) for name in constant_field_names
        }
        dataset_name = str(handle.attrs.get("dataset_name", path.stem))

    expected_shape = next(iter(variable_arrays.values())).shape
    if len(expected_shape) != 4:
        raise ValueError(
            f"Expected variable field shape (1, time, x, y), got {expected_shape} "
            f"for {variable_field_names[0]} in {path}"
        )
    mismatched_shapes = {
        name: values.shape
        for name, values in variable_arrays.items()
        if values.shape != expected_shape
    }
    if mismatched_shapes:
        raise ValueError(
            f"Variable fields in {path} do not share shape {expected_shape}: "
            f"{mismatched_shapes}"
        )
    if expected_shape[0] != 1:
        raise ValueError(
            f"Expected exactly one trajectory in {path}, found {expected_shape[0]}"
        )

    trajectory_steps = int(expected_shape[1])
    if trajectory_steps <= input_steps:
        raise ValueError(
            f"Trajectory {path} has {trajectory_steps} frames, which does not leave "
            f"a future frame after input_steps={input_steps}"
        )

    fields = np.stack(
        [variable_arrays[name] for name in variable_field_names],
        axis=-1,
    )
    references = {
        name: fields[:, input_steps:, ..., channel]
        for channel, name in enumerate(variable_field_names)
    }
    spatial_resolution = tuple(int(value) for value in expected_shape[2:])
    constants = None
    if constant_field_names:
        constant_arrays: list[np.ndarray] = []
        for name in constant_field_names:
            value = constant_values[name]
            if value.ndim != 0:
                raise ValueError(
                    f"Expected root attribute {name!r} to be scalar in {path}, "
                    f"got shape {value.shape}"
                )
            constant_arrays.append(
                np.full(
                    (1, *spatial_resolution),
                    value.item(),
                    dtype=np.float32,
                )
            )
        constants = np.stack(constant_arrays, axis=-1)
    metadata = FieldDatasetMetadata(
        dataset_name=dataset_name,
        n_spatial_dims=2,
        field_names={0: list(variable_field_names)},
        constant_field_names={0: list(constant_field_names)},
        scalar_names=[],
        constant_scalar_names=[],
        boundary_condition_types=["OPEN", "OPEN"],
        spatial_resolution=spatial_resolution,
    )
    return PredictionSample(
        input_fields=fields[:, :input_steps],
        n_steps=trajectory_steps - input_steps,
        variable_field_names=variable_field_names,
        constant_field_names=constant_field_names,
        constant_fields=constants,
        reference_fields=references,
        metadata=metadata,
        sample_index=0,
        start_step=input_steps - 1,
    )


def _prediction_horizon(
    predictor: WalrusPredictor,
    *,
    future_steps: int,
    input_steps: int,
) -> int:
    """Translate future-frame count to Walrus's causal rollout horizon."""

    if getattr(predictor.model, "causal_in_time", False):
        return future_steps + input_steps - 1
    return future_steps


def _validate_prediction_length(result: Any, expected_steps: int) -> None:
    if not result.fields:
        raise ValueError("Inference returned no prediction fields")
    wrong_lengths: dict[str, int | None] = {}
    for name, values in result.fields.items():
        length = int(values.shape[1]) if getattr(values, "ndim", 0) >= 2 else None
        if length != expected_steps:
            wrong_lengths[name] = length
    if wrong_lengths:
        raise RuntimeError(
            f"Inference should have returned {expected_steps} future frames per field; "
            f"received lengths {wrong_lengths}"
        )


def clean_rollout(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    num_rollout_steps: int = 100,
    input_steps: int | None = None,
    output_path: str | Path | None = None,
    device: str = "auto",
    layout_path: str | Path | None = None,
    visualization_field: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run direct checkpoint inference without entering the Walrus train loop.

    visualization_field defaults to the first predicted (variable) field.
    """
    run_started_at = perf_counter()
    log_fn = log or _default_log
    print("Starting Rollout")
    _log_timing(
        log_fn,
        "clean_rollout_started",
        run_started_at=run_started_at,
    )
    setup_started_at = perf_counter()
    if num_rollout_steps < 1:
        raise ValueError("num_rollout_steps must be >= 1")
    if input_steps is not None and input_steps < 1:
        raise ValueError("input_steps must be >= 1")

    checkpoint_dir, checkpoint_id = _checkpoint_identifier(checkpoint_path)
    config_path = Path(effective_config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Effective config does not exist: {config_path}")
    trajectory_files = discover_trajectory_files(dataset_path)
    resolved_layout_path = (
        Path(layout_path).expanduser().resolve() if layout_path is not None else None
    )
    if resolved_layout_path is not None and not resolved_layout_path.is_file():
        raise FileNotFoundError(f"HDF5 layout does not exist: {resolved_layout_path}")

    resolved_output_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(checkpoint_dir)
    )
    resolved_output_path.mkdir(parents=True, exist_ok=True)
    _log_timing(
        log_fn,
        "setup_complete",
        run_started_at=run_started_at,
        phase_started_at=setup_started_at,
    )

    model_loading_started_at = perf_counter()
    log_fn(f"Loading checkpoint {checkpoint_dir} on {device}")
    _log_timing(
        log_fn,
        "model_loading_started",
        run_started_at=run_started_at,
    )
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=config_path,
        device=device,
    )
    _log_timing(
        log_fn,
        "model_loading_complete",
        run_started_at=run_started_at,
        phase_started_at=model_loading_started_at,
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

    outputs: list[dict[str, Any]] = []
    for sample_number, trajectory_path in enumerate(trajectory_files):
        trajectory_started_at = perf_counter()
        log_fn(
            f"Running sample {sample_number} from {trajectory_path.name} "
            f"with up to {num_rollout_steps} rollout steps"
        )
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_started",
            run_started_at=run_started_at,
        )
        data_loading_started_at = perf_counter()
        if resolved_layout_path is None and _uses_grouped_well_layout(trajectory_path):
            sample = _select_grouped_well_sample(
                trajectory_path,
                input_steps=resolved_input_steps,
                variable_field_names=variable_field_names,
                constant_field_names=constant_field_names,
            )
        else:
            selector = DatasetSelector.from_hdf5(
                trajectory_path,
                layout=resolved_layout_path,
            )
            sample_count = selector.sample_count()
            if sample_count != 1:
                raise ValueError(
                    f"Expected exactly one trajectory in {trajectory_path}, "
                    f"found {sample_count}"
                )
            sample = selector.select(
                index=0,
                input_steps=resolved_input_steps,
                n_steps=None,
            )
        actual_steps = min(num_rollout_steps, sample.n_steps)
        sample = _clip_sample(sample, actual_steps)
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_data_loading_complete",
            run_started_at=run_started_at,
            phase_started_at=data_loading_started_at,
            frames=actual_steps,
        )
        predictor_horizon = _prediction_horizon(
            predictor,
            future_steps=actual_steps,
            input_steps=resolved_input_steps,
        )
        inference_started_at = perf_counter()
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_inference_started",
            run_started_at=run_started_at,
            frames=actual_steps,
        )
        result = predictor.predict(sample, n_steps=predictor_horizon)
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_inference_complete",
            run_started_at=run_started_at,
            phase_started_at=inference_started_at,
            frames=actual_steps,
        )
        _validate_prediction_length(result, actual_steps)
        if result.metadata is not None:
            result.metadata["n_steps"] = actual_steps

        prefix = f"{checkpoint_id}_sample_{sample_number:04d}"
        dump_saving_started_at = perf_counter()
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_npy_saving_started",
            run_started_at=run_started_at,
            frames=actual_steps,
        )
        dump_paths = result.save_compare_dumps(resolved_output_path, prefix=prefix)
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_npy_saving_complete",
            run_started_at=run_started_at,
            phase_started_at=dump_saving_started_at,
            frames=actual_steps,
        )
        available = list(result.fields or {})
        field_to_render = visualization_field or (available[0] if available else None)
        if field_to_render is None or field_to_render not in available:
            raise ValueError(
                f"Visualization field {field_to_render!r} is not predicted; "
                f"available fields: {available}"
            )
        video_path = resolved_output_path / f"{prefix}_{field_to_render}_comparison.mp4"
        visualization_started_at = perf_counter()
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_visualization_started",
            run_started_at=run_started_at,
            frames=actual_steps,
        )
        rendered_path = render_rollout_video(
            ypred_path=dump_paths["ypred"],
            yref_path=dump_paths.get("yref"),
            output_path=video_path,
            channel_index=available.index(field_to_render),
        )
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_visualization_complete",
            run_started_at=run_started_at,
            phase_started_at=visualization_started_at,
            frames=actual_steps,
        )
        outputs.append(
            {
                "sample_number": sample_number,
                "trajectory_path": str(trajectory_path),
                "num_rollout_steps": actual_steps,
                "ypred_path": str(dump_paths["ypred"]),
                "yref_path": str(dump_paths["yref"]),
                "video_path": str(rendered_path),
            }
        )
        _log_timing(
            log_fn,
            f"sample_{sample_number:04d}_complete",
            run_started_at=run_started_at,
            phase_started_at=trajectory_started_at,
            frames=actual_steps,
        )

    report = {
        "checkpoint_path": str(checkpoint_dir),
        "effective_config_path": str(config_path),
        "dataset_path": str(Path(dataset_path).expanduser().resolve()),
        "output_path": str(resolved_output_path),
        "input_steps": resolved_input_steps,
        "requested_rollout_steps": num_rollout_steps,
        "outputs": outputs,
    }
    _log_timing(
        log_fn,
        "clean_rollout_complete",
        run_started_at=run_started_at,
        phase_started_at=run_started_at,
    )
    return report

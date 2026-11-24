"""Unpooled temporal- and spatial-mixing activations of every processor block, per rollout step.

Written by Lohith Kanduku (``lkanduku/walrus-tusk``, uncommitted, last modified 2026-10-12;
it produced the manuscript's ``teacher_also_sample_0000001.h5`` files). Copied into walrus-tusk
on 2026-11-23 and ported: The Well-format data (no ``layout_path``) now goes through Walrus' own
dataset and rollout loop (``walrus_tusk.core.well_rollout.WellInference``) instead of the
retired walrus-tusk reader, which fed constants and field slots that did not match training.
The HDF5 layout (``frames/timestep_*/processor/block_*/{temporal,spatial}``, optional
``teacher_forced/frames``) is unchanged; Walrus-engine files have ``format_version`` 3 and an
``engine`` attribute. Custom HDF5 layouts keep the generic ``WalrusPredictor`` path.
"""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import torch

from walrus_tusk.core.clean_rollout import (
    _checkpoint_identifier,
    _clip_sample,
    _configured_field_names,
    _input_steps_from_predictor,
    _prediction_horizon,
    discover_trajectory_files,
)
from walrus_tusk.core.latent_extraction import RESUME_ROLLOUT_SETTINGS, _load_sample, _stack_reference_fields
from walrus_tusk.core.predictor import WalrusPredictor


FORMAT_NAME = "walrus_tusk_full_processor_activations_hdf5"
FORMAT_VERSION = 2  # generic-reader (custom layout) files
FORMAT_VERSION_WELL = 3  # The Well-format data through Walrus' dataset + Trainer.rollout_model
ENGINE_WELL = "walrus_mixed_well_dataset+trainer_rollout_model"
CAPTURE_STAGES = ("temporal", "spatial")


def _default_log(message: str) -> None:
    print(f"[extract_all_latents] {message}", flush=True)


def _h5py() -> Any:
    try:
        import h5py  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "h5py is required for full latent extraction. Install walrus-tusk[latent]."
        ) from exc
    return h5py


def _tensor_from_output(output: Any, *, stage: str) -> torch.Tensor:
    tensor = output[0] if isinstance(output, tuple) else output
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"The {stage} processor hook expected a tensor output, got {type(tensor)!r}."
        )
    return tensor.detach().cpu().contiguous()


def _numpy_activation(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    torch_dtype = str(tensor.dtype)
    try:
        return tensor.numpy(), torch_dtype
    except TypeError as exc:
        raise TypeError(
            f"Cannot store processor activation dtype {torch_dtype} in HDF5 without "
            "conversion. Full latent extraction preserves the inference dtype."
        ) from exc


def _stable_trajectory_seed(base_seed: int, trajectory_path: Path) -> int:
    digest = hashlib.sha256(str(trajectory_path.resolve()).encode("utf-8")).digest()
    path_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return int((int(base_seed) + path_seed) % (2**32))


def _trajectory_output_path(output_dir: Path, trajectory_path: Path) -> Path:
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", trajectory_path.stem).strip("._")
    safe_stem = safe_stem or "trajectory"
    digest = hashlib.sha256(str(trajectory_path.resolve()).encode("utf-8")).hexdigest()[:12]
    return output_dir / f"{safe_stem}_{digest}.h5"


def _metadata_value(value: Any) -> Any:
    if isinstance(value, (str, bytes, int, float, bool, np.number)):
        return value
    return json.dumps(value, sort_keys=True)


def _initialize_or_validate_file(handle: Any, metadata: Mapping[str, Any]) -> None:
    checks = (
        "format",
        "format_version",
        "checkpoint_path",
        "effective_config_path",
        "trajectory_path",
        "input_steps",
        "processor_blocks",
        "capture_stages",
        "temporal_selection",
        "rollout_mode",
        "base_random_seed",
        "trajectory_random_seed",
    )
    if "format" in handle.attrs:
        mismatches: list[str] = []
        for key in checks:
            existing = handle.attrs.get(key)
            expected = _metadata_value(metadata[key])
            if isinstance(existing, bytes):
                existing = existing.decode("utf-8")
            if existing != expected:
                mismatches.append(
                    f"{key}: existing={existing!r}, current={expected!r}"
                )
        if "rollout_settings" in metadata and "rollout_settings" in handle.attrs:
            old_settings = handle.attrs["rollout_settings"]
            if isinstance(old_settings, bytes):
                old_settings = old_settings.decode("utf-8")
            old_settings = json.loads(old_settings)
            new_settings = metadata["rollout_settings"] or {}
            for key in RESUME_ROLLOUT_SETTINGS:
                if key in old_settings and old_settings.get(key) != new_settings.get(key):
                    mismatches.append(
                        f"rollout_settings.{key}: existing={old_settings.get(key)!r}, "
                        f"current={new_settings.get(key)!r}"
                    )
        if mismatches:
            raise ValueError(
                "Cannot resume full latent extraction because output metadata differs: "
                + "; ".join(mismatches)
            )
    for key, value in metadata.items():
        handle.attrs[key] = _metadata_value(value)
    handle.require_group("frames")


def _frame_name(predicted_timestep: int) -> str:
    return f"timestep_{predicted_timestep:08d}"


class _ProcessorActivationWriter(AbstractContextManager["_ProcessorActivationWriter"]):
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        frames: Any,
        start_step: int,
        input_steps: int,
        expected_frames: int,
        only_last: bool,
        log: Callable[[str], None],
    ) -> None:
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) < 1:
            raise ValueError("Full latent extraction requires a nonempty model.blocks.")
        for index, block in enumerate(blocks):
            if not hasattr(block, "time_mixing") or not hasattr(block, "space_mixing"):
                raise ValueError(
                    f"Processor block {index} must expose time_mixing and space_mixing."
                )
        self.model = model
        self.blocks = blocks
        self.frames = frames
        self.start_step = int(start_step)
        self.input_steps = int(input_steps)
        self.expected_frames = int(expected_frames)
        self.only_last = bool(only_last)
        self.log = log
        self._handles: list[Any] = []
        self._call_index = -1
        self._current_temporal_shape: tuple[int, ...] | None = None
        self._first_frame_bytes = 0
        self._estimate_logged = False

    @property
    def captured_frames(self) -> int:
        return self._call_index + 1

    def __enter__(self) -> "_ProcessorActivationWriter":
        for block_index, block in enumerate(self.blocks):
            self._handles.append(
                block.time_mixing.register_forward_hook(
                    self._make_hook(block_index=block_index, stage="temporal")
                )
            )
            self._handles.append(
                block.space_mixing.register_forward_hook(
                    self._make_hook(block_index=block_index, stage="spatial")
                )
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, *, block_index: int, stage: str) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = _tensor_from_output(output, stage=stage)
            if block_index == 0 and stage == "temporal":
                self._start_next_frame()
            if self._call_index < 0:
                raise RuntimeError("Processor hooks fired before a rollout frame was started.")
            if stage == "temporal":
                if tensor.ndim < 4:
                    raise ValueError(
                        "Temporal activation must have T x B x C x spatial... shape; "
                        f"got {tuple(tensor.shape)}."
                    )
                self._current_temporal_shape = tuple(int(v) for v in tensor.shape)
                activation = tensor[-1:] if self.only_last else tensor
            else:
                if self._current_temporal_shape is None:
                    raise RuntimeError("Spatial attention ran before temporal attention.")
                time_steps, batch_size = self._current_temporal_shape[:2]
                if tensor.shape[0] != time_steps * batch_size:
                    raise ValueError(
                        "Spatial activation leading dimension does not match T*B: "
                        f"shape={tuple(tensor.shape)}, T={time_steps}, B={batch_size}."
                    )
                activation = tensor.reshape(
                    time_steps, batch_size, *tensor.shape[1:]
                )
                if self.only_last:
                    activation = activation[-1:]
            self._write_activation(
                block_index=block_index,
                stage=stage,
                activation=activation,
            )

        return hook

    def _start_next_frame(self) -> None:
        if self._call_index >= 0:
            self._complete_frame(self._call_index)
        self._call_index += 1
        if self._call_index >= self.expected_frames:
            raise RuntimeError(
                f"Model produced more than {self.expected_frames} rollout invocations."
            )
        predicted_timestep = self.start_step + 1 + self._call_index
        name = _frame_name(predicted_timestep)
        if name in self.frames and not bool(
            self.frames[name].attrs.get("complete", False)
        ):
            del self.frames[name]
        frame = self.frames.require_group(name)
        if "context_timesteps" not in frame:
            context_end = self.start_step + self._call_index
            context_start = context_end - self.input_steps + 1
            frame.create_dataset(
                "context_timesteps",
                data=np.arange(context_start, context_end + 1, dtype=np.int64),
            )
            frame.attrs["rollout_index"] = self._call_index
            frame.attrs["predicted_timestep"] = predicted_timestep
            frame.attrs["context_end_timestep"] = context_end
            frame.attrs["complete"] = False

    def _write_activation(
        self,
        *,
        block_index: int,
        stage: str,
        activation: torch.Tensor,
    ) -> None:
        predicted_timestep = self.start_step + 1 + self._call_index
        frame = self.frames[_frame_name(predicted_timestep)]
        if bool(frame.attrs.get("complete", False)):
            return
        block = frame.require_group("processor").require_group(
            f"block_{block_index:03d}"
        )
        if stage in block:
            raise RuntimeError(
                f"Duplicate {stage} capture for block {block_index}, "
                f"predicted timestep {predicted_timestep}."
            )
        array, torch_dtype = _numpy_activation(activation)
        dataset = block.create_dataset(
            stage,
            data=array,
            compression="gzip",
            shuffle=True,
        )
        dataset.attrs["axis_order"] = "T,B,C," + ",".join(
            f"X{index}" for index in range(max(0, array.ndim - 3))
        )
        dataset.attrs["torch_dtype"] = torch_dtype
        if self._call_index == 0:
            self._first_frame_bytes += int(array.nbytes)
            if (
                block_index == len(self.blocks) - 1
                and stage == "spatial"
                and not self._estimate_logged
            ):
                estimate = self._first_frame_bytes * self.expected_frames
                self.log(
                    "Estimated uncompressed activation payload for this trajectory: "
                    f"{estimate / (1024**3):.3f} GiB "
                    f"({self._first_frame_bytes / (1024**2):.3f} MiB/frame)"
                )
                self._estimate_logged = True

    def _frame_is_complete(self, call_index: int) -> bool:
        predicted_timestep = self.start_step + 1 + call_index
        frame = self.frames[_frame_name(predicted_timestep)]
        processor = frame.get("processor")
        if processor is None:
            return False
        for block_index in range(len(self.blocks)):
            name = f"block_{block_index:03d}"
            if name not in processor:
                return False
            if any(stage not in processor[name] for stage in CAPTURE_STAGES):
                return False
        return True

    def _complete_frame(self, call_index: int) -> None:
        predicted_timestep = self.start_step + 1 + call_index
        frame = self.frames[_frame_name(predicted_timestep)]
        if bool(frame.attrs.get("complete", False)):
            return
        if not self._frame_is_complete(call_index):
            raise RuntimeError(
                f"Processor captures are incomplete for predicted timestep {predicted_timestep}."
            )
        frame.attrs["complete"] = True
        self.frames.file.flush()

    def finish(self) -> None:
        if self._call_index >= 0:
            self._complete_frame(self._call_index)
        if self.captured_frames != self.expected_frames:
            raise RuntimeError(
                f"Expected {self.expected_frames} rollout activations, captured "
                f"{self.captured_frames}."
            )


def _completed_timesteps(frames: Any) -> set[int]:
    completed: set[int] = set()
    for frame in frames.values():
        if bool(frame.attrs.get("complete", False)):
            completed.add(int(frame.attrs["predicted_timestep"]))
    return completed


def _seed_inference(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _teacher_forced_samples(
    sample: Any,
    *,
    variable_field_names: tuple[str, ...],
    input_steps: int,
    steps: int,
) -> Iterator[Any]:
    references = _stack_reference_fields(
        sample,
        variable_field_names=variable_field_names,
        steps=steps,
    )
    full_fields = np.concatenate(
        [np.asarray(sample.input_fields, dtype=np.float32), references],
        axis=1,
    )
    base_start_step = int(
        sample.start_step if sample.start_step is not None else input_steps - 1
    )
    for step in range(steps):
        step_references = {
            name: np.asarray(values, dtype=np.float32)[:, step : step + 1]
            for name, values in (sample.reference_fields or {}).items()
        }
        yield replace(
            sample,
            input_fields=full_fields[:, step : step + input_steps],
            n_steps=1,
            reference_fields=step_references,
            start_step=base_start_step + step,
        )


def _is_full_activation_output(path: Path, h5py: Any) -> bool:
    try:
        with h5py.File(path, "r") as handle:
            value = handle.attrs.get("format")
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            return value == FORMAT_NAME
    except OSError:
        return False


def extract_all_latents(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    max_rollout_frames: int | None = None,
    input_steps: int | None = None,
    device: str = "auto",
    layout_path: str | Path | None = None,
    random_seed: int = 0,
    only_last: bool = False,
    include_teacher_forced: bool = False,
    log: Callable[[str], None] | None = None,
    precision: str = "config",
) -> dict[str, Any]:
    """Store autoregressive and optional teacher-forced processor activations.

    The Well-format data (no ``layout_path``) is handled by ``_extract_all_latents_well``
    (Walrus' dataset + ``Trainer.rollout_model``; ``precision`` applies there).
    """
    if layout_path is None:
        from walrus_tusk.core.well_rollout import is_well_format

        well_files = discover_trajectory_files(dataset_path)
        if well_files and is_well_format(well_files[0]):
            return _extract_all_latents_well(
                checkpoint_path=checkpoint_path,
                effective_config_path=effective_config_path,
                dataset_path=dataset_path,
                output_dir=output_dir,
                max_rollout_frames=max_rollout_frames,
                input_steps=input_steps,
                device=device,
                random_seed=random_seed,
                only_last=only_last,
                include_teacher_forced=include_teacher_forced,
                log=log,
                precision=precision,
            )

    started_at = perf_counter()
    log_fn = log or _default_log
    if max_rollout_frames is not None and max_rollout_frames < 1:
        raise ValueError("max_rollout_frames must be >= 1 when provided")
    if input_steps is not None and input_steps < 1:
        raise ValueError("input_steps must be >= 1 when provided")
    if random_seed < 0:
        raise ValueError("random_seed must be >= 0")

    checkpoint_dir, _checkpoint_id = _checkpoint_identifier(checkpoint_path)
    config_path = Path(effective_config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Effective config does not exist: {config_path}")
    resolved_output = Path(output_dir).expanduser().resolve()
    fixed_output_path = (
        resolved_output if resolved_output.suffix.lower() == ".h5" else None
    )
    resolved_output_dir = (
        fixed_output_path.parent if fixed_output_path is not None else resolved_output
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    resolved_layout_path = (
        Path(layout_path).expanduser().resolve() if layout_path is not None else None
    )
    if resolved_layout_path is not None and not resolved_layout_path.is_file():
        raise FileNotFoundError(f"HDF5 layout does not exist: {resolved_layout_path}")

    h5py = _h5py()
    trajectory_files = [
        path
        for path in discover_trajectory_files(dataset_path)
        if not _is_full_activation_output(path, h5py)
    ]
    if not trajectory_files:
        raise FileNotFoundError(
            "No input trajectory files remain after excluding full-activation outputs."
        )
    if fixed_output_path is not None and len(trajectory_files) != 1:
        raise ValueError(
            "A fixed .h5 output path requires exactly one input trajectory; "
            f"discovered {len(trajectory_files)}. Use an output directory when "
            "extracting multiple trajectories."
        )
    log_fn(f"Loading checkpoint {checkpoint_dir} on {device}")
    predictor = WalrusPredictor.from_checkpoint(
        checkpoint_path=checkpoint_dir,
        config_path=config_path,
        device=device,
    )
    resolved_input_steps = input_steps or _input_steps_from_predictor(predictor)
    variable_field_names = _configured_field_names(
        predictor, "variable_field_names"
    )
    constant_field_names = _configured_field_names(
        predictor, "constant_field_names"
    )
    processor_blocks = len(getattr(predictor.model, "blocks", []))
    if processor_blocks < 1:
        raise ValueError("Full latent extraction requires a nonempty model.blocks.")

    outputs: list[str] = []
    total_frames = 0
    total_teacher_forced_frames = 0
    skipped_trajectories = 0
    skipped_autoregressive_trajectories = 0
    skipped_teacher_forced_trajectories = 0
    for trajectory_number, trajectory_path in enumerate(trajectory_files, start=1):
        sample = _load_sample(
            trajectory_path,
            input_steps=resolved_input_steps,
            variable_field_names=variable_field_names,
            constant_field_names=constant_field_names,
            layout_path=resolved_layout_path,
        )
        available_future_frames = int(sample.n_steps)
        actual_frames = (
            available_future_frames
            if max_rollout_frames is None
            else min(max_rollout_frames, available_future_frames)
        )
        if actual_frames < 1:
            raise ValueError(f"Trajectory has no future frames: {trajectory_path}")
        sample = _clip_sample(sample, actual_frames)
        start_step = int(
            sample.start_step
            if sample.start_step is not None
            else resolved_input_steps - 1
        )
        expected_timesteps = {
            start_step + 1 + index for index in range(actual_frames)
        }
        trajectory_seed = _stable_trajectory_seed(random_seed, trajectory_path)
        output_path = fixed_output_path or _trajectory_output_path(
            resolved_output_dir, trajectory_path
        )
        metadata = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "checkpoint_path": str(checkpoint_dir),
            "effective_config_path": str(config_path),
            "dataset_path": str(Path(dataset_path).expanduser().resolve()),
            "trajectory_path": str(trajectory_path),
            "trajectory_id": sample.sample_id or trajectory_path.stem,
            "sample_index": (
                trajectory_number - 1
                if sample.sample_index is None
                else int(sample.sample_index)
            ),
            "input_steps": resolved_input_steps,
            "available_future_frames": available_future_frames,
            "extracted_rollout_frames": actual_frames,
            "max_rollout_frames": max_rollout_frames,
            "processor_blocks": processor_blocks,
            "capture_stages": list(CAPTURE_STAGES),
            "temporal_selection": (
                "last_causal_keepdim" if only_last else "all_context_timesteps"
            ),
            "activation_axis_order": "T,B,C,spatial...",
            "rollout_mode": "autoregressive",
            "aggregation": "none",
            "variable_field_names": list(variable_field_names),
            "constant_field_names": list(constant_field_names),
            "base_random_seed": int(random_seed),
            "trajectory_random_seed": trajectory_seed,
        }

        with h5py.File(output_path, "a") as handle:
            _initialize_or_validate_file(handle, metadata)
            autoregressive_frames = handle["frames"]
            completed_autoregressive = _completed_timesteps(autoregressive_frames)
            autoregressive_complete = expected_timesteps.issubset(
                completed_autoregressive
            )
            teacher_group = None
            teacher_frames = None
            teacher_complete = not include_teacher_forced
            if include_teacher_forced:
                teacher_group = handle.require_group("teacher_forced")
                teacher_group.attrs["rollout_mode"] = "teacher_forced"
                teacher_group.attrs["context_source"] = "ground_truth_sliding_window"
                teacher_frames = teacher_group.require_group("frames")
                completed_teacher = _completed_timesteps(teacher_frames)
                teacher_complete = expected_timesteps.issubset(completed_teacher)

            capture_modes = {"autoregressive"}
            if "teacher_forced" in handle or include_teacher_forced:
                capture_modes.add("teacher_forced")
            handle.attrs["capture_modes"] = _metadata_value(sorted(capture_modes))
            if include_teacher_forced:
                handle.attrs["teacher_forced_context"] = "ground_truth_sliding_window"

            if autoregressive_complete:
                skipped_autoregressive_trajectories += 1
            if include_teacher_forced and teacher_complete:
                skipped_teacher_forced_trajectories += 1
            if autoregressive_complete and teacher_complete:
                skipped_trajectories += 1
                log_fn(
                    f"Skipping all requested modes for complete trajectory "
                    f"{trajectory_path.name} "
                    f"({trajectory_number}/{len(trajectory_files)})"
                )
                outputs.append(str(output_path))
                total_frames += actual_frames
                if include_teacher_forced:
                    total_teacher_forced_frames += actual_frames
                continue

            handle.attrs["complete"] = False

            if not autoregressive_complete:
                _seed_inference(trajectory_seed)
                horizon = _prediction_horizon(
                    predictor,
                    future_steps=actual_frames,
                    input_steps=resolved_input_steps,
                )
                log_fn(
                    f"Extracting {actual_frames} autoregressive frames from "
                    f"{trajectory_path.name} "
                    f"({trajectory_number}/{len(trajectory_files)})"
                )
                with _ProcessorActivationWriter(
                    model=predictor.model,
                    frames=autoregressive_frames,
                    start_step=start_step,
                    input_steps=resolved_input_steps,
                    expected_frames=actual_frames,
                    only_last=only_last,
                    log=log_fn,
                ) as writer:
                    predictor.predict(sample, n_steps=horizon)
                    writer.finish()

            if include_teacher_forced and not teacher_complete:
                if teacher_group is None or teacher_frames is None:
                    raise RuntimeError("Teacher-forced output groups were not initialized.")
                teacher_group.attrs["complete"] = False
                _seed_inference(trajectory_seed)
                one_step_horizon = _prediction_horizon(
                    predictor,
                    future_steps=1,
                    input_steps=resolved_input_steps,
                )
                log_fn(
                    f"Extracting {actual_frames} teacher-forced frames from "
                    f"{trajectory_path.name} "
                    f"({trajectory_number}/{len(trajectory_files)})"
                )
                with _ProcessorActivationWriter(
                    model=predictor.model,
                    frames=teacher_frames,
                    start_step=start_step,
                    input_steps=resolved_input_steps,
                    expected_frames=actual_frames,
                    only_last=only_last,
                    log=log_fn,
                ) as writer:
                    for teacher_sample in _teacher_forced_samples(
                        sample,
                        variable_field_names=variable_field_names,
                        input_steps=resolved_input_steps,
                        steps=actual_frames,
                    ):
                        predictor.predict(teacher_sample, n_steps=one_step_horizon)
                    writer.finish()
                teacher_group.attrs["complete"] = True

            completed_autoregressive = _completed_timesteps(autoregressive_frames)
            autoregressive_complete = expected_timesteps.issubset(
                completed_autoregressive
            )
            if include_teacher_forced:
                if teacher_group is None or teacher_frames is None:
                    raise RuntimeError("Teacher-forced output groups were not initialized.")
                completed_teacher = _completed_timesteps(teacher_frames)
                teacher_complete = expected_timesteps.issubset(completed_teacher)
                teacher_group.attrs["complete"] = teacher_complete
            handle.attrs["complete"] = autoregressive_complete and teacher_complete
            handle.flush()
        outputs.append(str(output_path))
        total_frames += actual_frames
        if include_teacher_forced:
            total_teacher_forced_frames += actual_frames
        log_fn(f"Saved full processor activations to {output_path}")

    elapsed = perf_counter() - started_at
    log_fn(
        f"Saved {total_frames} rollout frames across {len(outputs)} trajectories "
        f"in {elapsed:.2f}s"
    )
    return {
        "output_dir": str(resolved_output_dir),
        "output_files": outputs,
        "num_trajectories": len(outputs),
        "num_rollout_frames": total_frames,
        "num_autoregressive_frames": total_frames,
        "num_teacher_forced_frames": total_teacher_forced_frames,
        "processor_blocks": processor_blocks,
        "capture_stages": list(CAPTURE_STAGES),
        "capture_modes": [
            "autoregressive",
            *(["teacher_forced"] if include_teacher_forced else []),
        ],
        "skipped_trajectories": skipped_trajectories,
        "skipped_autoregressive_trajectories": skipped_autoregressive_trajectories,
        "skipped_teacher_forced_trajectories": skipped_teacher_forced_trajectories,
        "random_seed": int(random_seed),
        "only_last": bool(only_last),
        "include_teacher_forced": bool(include_teacher_forced),
    }


def _extract_all_latents_well(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    max_rollout_frames: int | None,
    input_steps: int | None,
    device: str,
    random_seed: int,
    only_last: bool,
    include_teacher_forced: bool,
    log: Callable[[str], None] | None,
    precision: str,
) -> dict[str, Any]:
    """``extract_all_latents`` for The Well-format data, on Walrus plumbing.

    Same outputs and resume rules as the generic path. Differences: each trajectory's seed is
    ``well_rollout.trajectory_seed(random_seed, file name)`` (as ``clean_rollout``), set before
    each of the two passes; ``constant_field_names`` records the constants the model received
    (``configured_constant_field_names`` the config's list).
    """
    from walrus_tusk.core import well_rollout as wr

    started_at = perf_counter()
    log_fn = log or _default_log
    if max_rollout_frames is not None and max_rollout_frames < 1:
        raise ValueError("max_rollout_frames must be >= 1 when provided")
    if random_seed < 0:
        raise ValueError("random_seed must be >= 0")
    h5py = _h5py()
    resolved_output = Path(output_dir).expanduser().resolve()
    fixed_output_path = resolved_output if resolved_output.suffix.lower() == ".h5" else None
    resolved_output_dir = fixed_output_path.parent if fixed_output_path is not None else resolved_output
    source = Path(dataset_path).expanduser().resolve()
    source_dir = source if source.is_dir() else source.parent
    if source.is_dir() and (resolved_output_dir == source_dir or source_dir in resolved_output_dir.parents):
        raise ValueError(
            f"Write activations outside the dataset directory {source_dir}: Walrus would read "
            "the output .h5 files as trajectories."
        )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    engine = wr.WellInference.load(
        checkpoint_path=checkpoint_path,
        effective_config_path=effective_config_path,
        dataset_path=dataset_path,
        num_rollout_steps=max_rollout_frames,
        device=device,
        precision=precision,
    )
    plan = engine.plan
    if engine.ensemble_size != 1:
        raise ValueError("Activation extraction needs validation_one_step_ensemble_size == 1")
    resolved_input_steps = int(wr._inner(plan.first_dataset).n_steps_input)
    if input_steps is not None and input_steps != resolved_input_steps:
        raise ValueError(
            f"input_steps={input_steps} differs from the run's n_steps_input={resolved_input_steps}; "
            "The Well-format data uses the run's value"
        )
    if fixed_output_path is not None and len(plan.files) != 1:
        raise ValueError(
            "A fixed .h5 output path requires exactly one input trajectory; "
            f"discovered {len(plan.files)}. Use an output directory when extracting multiple trajectories."
        )
    processor_blocks = len(getattr(engine.model, "blocks", []))
    if processor_blocks < 1:
        raise ValueError("Full latent extraction requires a nonempty model.blocks.")
    settings = engine.settings()

    outputs: list[str] = []
    total_frames = total_teacher_forced_frames = 0
    skipped_trajectories = skipped_autoregressive = skipped_teacher_forced = 0
    for index, trajectory_path in enumerate(plan.files):
        trajectory = engine.trajectory(index, base_seed=random_seed)
        actual_frames = trajectory.rollout_frames
        if actual_frames < 1:
            raise ValueError(f"Trajectory has no future frames: {trajectory_path}")
        start_step = trajectory.start_step
        expected_timesteps = {start_step + 1 + i for i in range(actual_frames)}
        output_path = fixed_output_path or _trajectory_output_path(resolved_output_dir, trajectory_path)
        loaded_constants = wr._constant_names(wr._inner(trajectory.dataset).original_metadata)
        metadata = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION_WELL,
            "engine": ENGINE_WELL,
            "checkpoint_path": str(plan.checkpoint_path),
            "effective_config_path": str(plan.effective_config_path),
            "dataset_path": str(plan.dataset_path),
            "trajectory_path": str(trajectory_path),
            "trajectory_id": trajectory_path.stem,
            "sample_index": index,
            "input_steps": resolved_input_steps,
            "available_future_frames": trajectory.trajectory_frames - resolved_input_steps,
            "extracted_rollout_frames": actual_frames,
            "max_rollout_frames": max_rollout_frames,
            "processor_blocks": processor_blocks,
            "capture_stages": list(CAPTURE_STAGES),
            "temporal_selection": "last_causal_keepdim" if only_last else "all_context_timesteps",
            "activation_axis_order": "T,B,C,spatial...",
            "rollout_mode": "autoregressive",
            "aggregation": "none",
            "variable_field_names": list(plan.variable_field_names),
            "constant_field_names": list(loaded_constants),
            "configured_constant_field_names": list(plan.constant_field_names),
            "base_random_seed": int(random_seed),
            "trajectory_random_seed": trajectory.seed,
            "rollout_settings": settings,
        }

        with h5py.File(output_path, "a") as handle:
            _initialize_or_validate_file(handle, metadata)
            autoregressive_frames = handle["frames"]
            autoregressive_complete = expected_timesteps.issubset(_completed_timesteps(autoregressive_frames))
            teacher_group = teacher_frames = None
            teacher_complete = not include_teacher_forced
            if include_teacher_forced:
                teacher_group = handle.require_group("teacher_forced")
                teacher_group.attrs["rollout_mode"] = "teacher_forced"
                teacher_group.attrs["context_source"] = "ground_truth_sliding_window"
                teacher_frames = teacher_group.require_group("frames")
                teacher_complete = expected_timesteps.issubset(_completed_timesteps(teacher_frames))
            capture_modes = {"autoregressive"}
            if "teacher_forced" in handle or include_teacher_forced:
                capture_modes.add("teacher_forced")
            handle.attrs["capture_modes"] = _metadata_value(sorted(capture_modes))
            if include_teacher_forced:
                handle.attrs["teacher_forced_context"] = "ground_truth_sliding_window"
            skipped_autoregressive += int(autoregressive_complete)
            skipped_teacher_forced += int(include_teacher_forced and teacher_complete)
            if autoregressive_complete and teacher_complete:
                skipped_trajectories += 1
                log_fn(f"Skipping all requested modes for complete trajectory {trajectory_path.name}")
            else:
                handle.attrs["complete"] = False
                if not autoregressive_complete:
                    log_fn(
                        f"Extracting {actual_frames} autoregressive frames from {trajectory_path.name} "
                        f"({index + 1}/{len(plan.files)}), seed {trajectory.seed}"
                    )
                    engine.seed(trajectory)
                    with _ProcessorActivationWriter(
                        model=engine.model, frames=autoregressive_frames, start_step=start_step,
                        input_steps=resolved_input_steps, expected_frames=actual_frames,
                        only_last=only_last, log=log_fn,
                    ) as writer:
                        engine.rollout(trajectory.batch)
                        writer.finish()
                if include_teacher_forced and not teacher_complete:
                    teacher_group.attrs["complete"] = False
                    log_fn(f"Extracting {actual_frames} teacher-forced frames from {trajectory_path.name}")
                    engine.seed(trajectory)
                    with _ProcessorActivationWriter(
                        model=engine.model, frames=teacher_frames, start_step=start_step,
                        input_steps=resolved_input_steps, expected_frames=actual_frames,
                        only_last=only_last, log=log_fn,
                    ) as writer:
                        for step in range(actual_frames):
                            engine.rollout(wr.teacher_forced_batch(trajectory.batch, step), max_steps=1)
                        writer.finish()
                autoregressive_complete = expected_timesteps.issubset(_completed_timesteps(autoregressive_frames))
                if include_teacher_forced:
                    teacher_complete = expected_timesteps.issubset(_completed_timesteps(teacher_frames))
                    teacher_group.attrs["complete"] = teacher_complete
                handle.attrs["complete"] = autoregressive_complete and teacher_complete
                handle.flush()
                log_fn(f"Saved full processor activations to {output_path}")
        outputs.append(str(output_path))
        total_frames += actual_frames
        if include_teacher_forced:
            total_teacher_forced_frames += actual_frames
        del trajectory

    log_fn(f"Saved {total_frames} rollout frames across {len(outputs)} trajectories in {perf_counter() - started_at:.2f}s")
    return {
        "output_dir": str(resolved_output_dir),
        "output_files": outputs,
        "num_trajectories": len(outputs),
        "num_rollout_frames": total_frames,
        "num_autoregressive_frames": total_frames,
        "num_teacher_forced_frames": total_teacher_forced_frames,
        "processor_blocks": processor_blocks,
        "capture_stages": list(CAPTURE_STAGES),
        "capture_modes": ["autoregressive", *(["teacher_forced"] if include_teacher_forced else [])],
        "skipped_trajectories": skipped_trajectories,
        "skipped_autoregressive_trajectories": skipped_autoregressive,
        "skipped_teacher_forced_trajectories": skipped_teacher_forced,
        "random_seed": int(random_seed),
        "only_last": bool(only_last),
        "include_teacher_forced": bool(include_teacher_forced),
        "engine": ENGINE_WELL,
    }

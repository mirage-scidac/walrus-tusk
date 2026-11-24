"""Pooled processor latents for The Well-format data, on Walrus plumbing.

``extract_latents`` routes The Well-format trajectories (no ``layout_path``) here. Data, field
layout, model loading and the rollout loop are those of ``walrus_tusk.core.well_rollout``
(Walrus' ``MixedWellDataset`` + ``Trainer.rollout_model``), so the latents are those of a
training-faithful rollout. Output columns, row layout and resume behaviour are unchanged from
``walrus_tusk.core.latent_extraction`` (custom HDF5 layouts still use that module's generic
reader); the metadata gains ``engine`` and the rollout settings.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable

import numpy as np
import torch

from walrus_tusk.core import well_rollout as wr
from walrus_tusk.core.dataset_selector import PredictionSample
from walrus_tusk.core.latent_extraction import (
    LATENT_SOURCE,
    POOLING,
    _append_rows,
    _custom_metric_summaries,
    _default_output_path,
    _field_summary,
    _initial_rows,
    _LatentRecorder,
    _load_custom_metric,
    _load_existing_rows,
    _package_provenance,
    _prediction_error_summaries,
    _save_latent_rows,
    _validate_resume_metadata,
)

ENGINE = "walrus_mixed_well_dataset+trainer_rollout_model"


def _per_field(tensor: torch.Tensor, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """``(1, T, *spatial, F)`` -> ``{name: (1, T, *spatial)}`` float32 arrays."""
    array = tensor.detach().float().cpu().numpy()
    if array.shape[-1] != len(names):
        raise ValueError(f"Expected {len(names)} fields, got shape {array.shape}")
    return {name: array[..., i] for i, name in enumerate(names)}


def _constant_summaries(trajectory: wr.WellTrajectory, steps: int) -> dict[str, np.ndarray]:
    """``<name>_mean`` for every constant field the loader provides (as training saw them)."""
    constants = trajectory.batch.get("constant_fields")
    if constants is None:
        return {}
    names = wr._constant_names(wr._inner(trajectory.dataset).metadata)
    values = constants.detach().float().cpu().numpy()
    if values.shape[-1] != len(names):
        return {}
    return {
        f"{name}_mean": np.full(steps, np.float32(np.nanmean(values[0, ..., i])), dtype=np.float32)
        for i, name in enumerate(names)
    }


def _prediction_sample(
    engine: wr.WellInference,
    trajectory: wr.WellTrajectory,
    reference_fields: dict[str, np.ndarray],
    steps: int,
) -> PredictionSample:
    """The trajectory as a ``PredictionSample`` (for custom metrics written against it)."""
    names = engine.plan.variable_field_names
    inputs = engine.unpad(trajectory.batch["input_fields"], trajectory).float().cpu().numpy()
    constants = trajectory.batch.get("constant_fields")
    return PredictionSample(
        input_fields=inputs,
        n_steps=steps,
        variable_field_names=names,
        constant_field_names=tuple(wr._constant_names(wr._inner(trajectory.dataset).metadata)),
        constant_fields=None if constants is None else constants.float().cpu().numpy(),
        reference_fields=reference_fields,
        sample_index=trajectory.index,
        sample_id=trajectory.path.stem,
        start_step=trajectory.start_step,
    )


def extract_latents_well(
    *,
    checkpoint_path: str | Path,
    effective_config_path: str | Path,
    dataset_path: str | Path,
    output_path: str | Path | None = None,
    config_id: str | None = None,
    num_rollout_steps: int | None = None,
    input_steps: int | None = None,
    device: str = "auto",
    max_trajectories: int | None = None,
    custom_metrics: Iterable[str] | None = None,
    include_teacher_forced: bool = True,
    save_every_trajectories: int = 5,
    resume: bool = True,
    seed: int = 0,
    precision: str = "config",
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Spatial-mean pooled output of the last processor block, per rollout step.

    Autoregressive rows come from one ``Trainer.rollout_model`` rollout per trajectory; with
    ``include_teacher_forced`` each step is repeated from the true preceding frames
    (``teacher_forced_batch``). Each trajectory is seeded from ``seed`` and its file name
    (as ``clean_rollout``), before each of the two passes.
    """
    started_at = perf_counter()
    log_fn = log or wr._log
    if num_rollout_steps is not None and num_rollout_steps < 1:
        raise ValueError("num_rollout_steps must be >= 1 when provided")
    if max_trajectories is not None and max_trajectories < 1:
        raise ValueError("max_trajectories must be >= 1 when provided")
    if save_every_trajectories < 1:
        raise ValueError("save_every_trajectories must be >= 1")

    engine = wr.WellInference.load(
        checkpoint_path=checkpoint_path,
        effective_config_path=effective_config_path,
        dataset_path=dataset_path,
        num_rollout_steps=num_rollout_steps,
        device=device,
        precision=precision,
    )
    plan = engine.plan
    if engine.ensemble_size != 1:
        raise ValueError("Latent extraction needs validation_one_step_ensemble_size == 1")
    resolved_input_steps = int(wr._inner(plan.first_dataset).n_steps_input)
    if input_steps is not None and input_steps != resolved_input_steps:
        raise ValueError(
            f"input_steps={input_steps} differs from the run's n_steps_input={resolved_input_steps}; "
            "The Well-format data uses the run's value"
        )
    checkpoint_label = wr._checkpoint_label(plan.checkpoint_path)
    resolved_config_id = config_id or checkpoint_label
    if not config_id:
        log_fn(
            f"WARNING: no --config-id; labelling this model {resolved_config_id!r} (the checkpoint name). "
            "Plots of several models need distinct ids: pass --config-id."
        )
    files = list(plan.files[:max_trajectories] if max_trajectories else plan.files)
    resolved_output_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(plan.checkpoint_path, resolved_config_id)
    )
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    loaded_custom_metrics = [_load_custom_metric(spec) for spec in (custom_metrics or [])]
    names = plan.variable_field_names

    metadata = {
        "format": "walrus_tusk_latent_embeddings_npz",
        "format_version": 1,
        "engine": ENGINE,
        "config_id": resolved_config_id,
        "checkpoint_path": str(plan.checkpoint_path),
        "effective_config_path": str(plan.effective_config_path),
        "dataset_path": str(plan.dataset_path),
        "latent_source": LATENT_SOURCE,
        "pooling": POOLING,
        "input_steps": resolved_input_steps,
        "num_trajectories": len(files),
        "variable_field_names": list(names),
        "constant_field_names": list(plan.constant_field_names),
        "custom_metrics": [spec for spec, _metric in loaded_custom_metrics],
        "include_teacher_forced": include_teacher_forced,
        "save_every_trajectories": save_every_trajectories,
        "num_rollout_steps": num_rollout_steps,
        "base_seed": int(seed),
        "rollout_settings": engine.settings(),
        "provenance": {
            "walrus_tusk": _package_provenance("walrus_tusk"),
            "walrus": _package_provenance("walrus"),
        },
    }
    rows = _initial_rows()
    existing_metadata: dict[str, Any] = {}
    if resume and resolved_output_path.is_file():
        rows, existing_metadata = _load_existing_rows(resolved_output_path)
        if existing_metadata.get("engine") != ENGINE:
            raise ValueError(
                f"Cannot resume {resolved_output_path}: it was written by "
                f"{existing_metadata.get('engine', 'the generic walrus-tusk reader')!r}, not {ENGINE!r}. "
                "Use a new --output-path or pass --no-resume."
            )
        _validate_resume_metadata(existing_metadata, metadata)
        log_fn(f"Resuming from {resolved_output_path}: {len(rows['embedding'])} existing rows")
    completed_paths = {str(path) for path in rows["trajectory_path"]}
    skipped = len(completed_paths)
    extracted = 0
    since_save = 0

    for index, path in enumerate(files):
        if str(path) in completed_paths:
            log_fn(f"Skipping already extracted trajectory {path.name} ({index + 1}/{len(files)})")
            continue
        trajectory = engine.trajectory(index, base_seed=seed)
        steps = trajectory.rollout_frames
        log_fn(f"Extracting {steps} latent steps from {path.name} ({index + 1}/{len(files)}), seed {trajectory.seed}")

        engine.seed(trajectory)
        with _LatentRecorder(engine.model) as recorder:
            y_pred, y_ref = engine.rollout(trajectory.batch)
        embeddings = recorder.pooled_embeddings()
        if embeddings.shape[0] != steps:
            raise RuntimeError(f"Expected {steps} embeddings for {path}, captured {embeddings.shape[0]}")
        predicted = _per_field(engine.unpad(y_pred, trajectory), names)
        reference = _per_field(engine.unpad(y_ref, trajectory), names)

        teacher_embeddings = None
        if include_teacher_forced:
            engine.seed(trajectory)
            vectors = []
            for step in range(steps):
                with _LatentRecorder(engine.model) as recorder:
                    engine.rollout(wr.teacher_forced_batch(trajectory.batch, step), max_steps=1)
                captured = recorder.pooled_embeddings()
                if captured.shape[0] != 1:
                    raise RuntimeError(f"Expected one teacher-forced embedding, captured {captured.shape[0]}")
                vectors.append(captured[0])
            teacher_embeddings = np.stack(vectors).astype(np.float32, copy=False)

        summaries: dict[str, np.ndarray] = {}
        for name, values in reference.items():
            summaries[f"{name}_mean"], summaries[f"{name}_max"] = _field_summary(values)
        summaries.update(_constant_summaries(trajectory, steps))
        summaries.update(_prediction_error_summaries(predicted, reference, steps=steps))
        custom = _custom_metric_summaries(
            loaded_custom_metrics,
            predicted_fields=predicted,
            reference_fields=reference,
            sample=_prediction_sample(engine, trajectory, reference, steps),
            steps=steps,
            trajectory_path=path,
        )
        overlap = set(summaries).intersection(custom)
        if overlap:
            raise ValueError(f"Custom metrics returned columns that already exist: {sorted(overlap)}")
        summaries.update(custom)

        common = dict(
            trajectory_id=path.stem,
            trajectory_path=path,
            sample_index=index,
            start_step=trajectory.start_step,
        )
        if teacher_embeddings is not None:
            paired = np.linalg.norm(embeddings - teacher_embeddings, axis=1).astype(np.float32)
            summaries["paired_latent_l2"] = paired
            summaries["latent_l2_to_teacher"] = paired
        _append_rows(rows, embeddings=embeddings, summaries=summaries, embedding_kind="autoregressive", **common)
        if teacher_embeddings is not None:
            teacher_summaries = dict(summaries)
            teacher_summaries["latent_l2_to_teacher"] = np.zeros(steps, dtype=np.float32)
            _append_rows(
                rows, embeddings=teacher_embeddings, summaries=teacher_summaries,
                embedding_kind="teacher_forced", **common,
            )
        completed_paths.add(str(path))
        extracted += 1
        since_save += 1
        if since_save >= save_every_trajectories:
            saved = _save_latent_rows(resolved_output_path, rows, metadata=metadata, is_partial=True)
            since_save = 0
            log_fn(f"Saved partial latent file: {saved['completed_trajectories']} trajectories, {saved['num_rows']} rows")
        del trajectory, y_pred, y_ref

    metadata = _save_latent_rows(resolved_output_path, rows, metadata=metadata, is_partial=False)
    log_fn(f"Saved {metadata['num_rows']} latent rows to {resolved_output_path} in {perf_counter() - started_at:.2f}s")
    return {
        "output_path": str(resolved_output_path),
        "config_id": resolved_config_id,
        "num_rows": metadata["num_rows"],
        "embedding_dim": metadata["embedding_dim"],
        "num_trajectories": metadata["num_trajectories"],
        "completed_trajectories": metadata["completed_trajectories"],
        "extracted_trajectories": extracted,
        "skipped_trajectories": skipped,
        "resumed": bool(existing_metadata),
        "latent_source": LATENT_SOURCE,
        "pooling": POOLING,
        "engine": ENGINE,
    }

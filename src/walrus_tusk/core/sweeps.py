from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import shutil
from typing import Any, Iterable

from walrus_tusk.core.config import _load_yaml, deep_merge, write_yaml


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    config_path: Path
    experiment_name: str
    output_dir: str
    overrides: dict[str, Any]


@dataclass(frozen=True)
class SweepBuildResult:
    name: str
    output_dir: Path
    trial_count: int
    manifest_path: Path
    configs_list_path: Path
    submit_script_path: Path
    trial_specs: tuple[TrialSpec, ...]


def _set_dotted(payload: dict[str, Any], dotted_key: str, value: Any) -> None:
    if not dotted_key or dotted_key.startswith(".") or dotted_key.endswith("."):
        raise ValueError(f"Invalid dotted key: {dotted_key!r}")
    cursor = payload
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            existing = {}
            cursor[part] = existing
        if not isinstance(existing, dict):
            raise ValueError(
                f"Cannot set {dotted_key!r}: {part!r} already contains a non-mapping value"
            )
        cursor = existing
    cursor[parts[-1]] = value


def apply_dotted_overrides(
    payload: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    out = deep_merge({}, payload)
    for key, value in overrides.items():
        _set_dotted(out, key, value)
    return out


def _grid(parameter_space: dict[str, Any]) -> Iterable[dict[str, Any]]:
    keys = list(parameter_space)
    values: list[list[Any]] = []
    for key in keys:
        raw_values = parameter_space[key]
        if not isinstance(raw_values, list) or not raw_values:
            raise ValueError(f"Sweep parameter {key!r} must be a non-empty list")
        values.append(raw_values)
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def _slug_value(value: Any) -> str:
    text = str(value).replace(".", "p").replace("-", "m")
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def _trial_name(
    base_name: str,
    sweep_name: str,
    trial_id: str,
    overrides: dict[str, Any],
) -> str:
    fragments = []
    for key, value in overrides.items():
        leaf = key.split(".")[-1]
        fragments.append(f"{leaf}{_slug_value(value)}")
    suffix = "_".join(fragments[:4])
    name = f"{base_name}_{sweep_name}_{trial_id}"
    if suffix:
        name = f"{name}_{suffix}"
    return name[:180]


def _join_output_dir(base_output_dir: Any, sweep_name: str, trial_id: str) -> str:
    base = Path(str(base_output_dir or "./outputs/walrus_tusk"))
    return str(base / "sweeps" / sweep_name / trial_id)


def _as_string_list(value: Any, *, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return [str(item) for item in value]


def _write_manifest(path: Path, trials: tuple[TrialSpec, ...]) -> None:
    lines = []
    for trial in trials:
        lines.append(
            json.dumps(
                {
                    "trial_id": trial.trial_id,
                    "config_path": str(trial.config_path),
                    "experiment_name": trial.experiment_name,
                    "output_dir": trial.output_dir,
                    "overrides": trial.overrides,
                },
                sort_keys=True,
            )
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _sbatch_line(key: str, value: Any) -> str:
    return f"#SBATCH --{key}={value}"


def _render_slurm_script(
    *,
    sweep_name: str,
    trial_count: int,
    slurm_cfg: dict[str, Any],
    working_dir: Path,
) -> str:
    if trial_count < 1:
        raise ValueError("Cannot render a SLURM script for an empty sweep")

    lines = ["#!/bin/bash -l"]
    scalar_options = {
        "account": slurm_cfg.get("account"),
        "partition": slurm_cfg.get("partition", "gpu"),
        "nodes": slurm_cfg.get("nodes", 1),
        "ntasks-per-node": slurm_cfg.get("ntasks_per_node", 1),
        "gpus-per-node": slurm_cfg.get("gpus_per_node", 1),
        "cpus-per-task": slurm_cfg.get("cpus_per_task", 8),
        "time": slurm_cfg.get("time", "08:00:00"),
        "mem": slurm_cfg.get("mem", "32G"),
        "constraint": slurm_cfg.get("constraint"),
        "job-name": slurm_cfg.get("job_name", sweep_name),
    }
    for key, value in scalar_options.items():
        if value is not None:
            lines.append(_sbatch_line(key, value))
    array_spec = f"0-{trial_count - 1}"
    max_parallel = slurm_cfg.get("array_max_parallel")
    if max_parallel is not None:
        array_spec = f"{array_spec}%{int(max_parallel)}"
    lines.append(_sbatch_line("array", array_spec))
    lines.extend(
        [
            "",
            "set -euo pipefail",
            "",
            'SCRIPT_PATH="${BASH_SOURCE[0]}"',
            'case "$SCRIPT_PATH" in',
            '  /*) ;;',
            '  *) SCRIPT_PATH="${SLURM_SUBMIT_DIR:-$PWD}/$SCRIPT_PATH" ;;',
            "esac",
            'SWEEP_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"',
            'LOG_DIR="$SWEEP_DIR/logs"',
            'mkdir -p "$LOG_DIR"',
            "",
            'if [ -n "${SLURM_JOB_ID:-}" ]; then',
            '  JOB_LOG_PATH="$LOG_DIR/${SLURM_JOB_NAME:-walrus_tusk_sweep}_${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.log"',
            '  exec > >(tee -a "$JOB_LOG_PATH") 2>&1',
            '  echo "[preflight] tee_log_path=$JOB_LOG_PATH"',
            "fi",
            "",
        ]
    )
    conda_env = slurm_cfg.get("conda_env")
    conda_profile = slurm_cfg.get(
        "conda_profile", "${HOME}/miniconda3/etc/profile.d/conda.sh"
    )
    if conda_env:
        lines.extend(
            [
                f"source {conda_profile}",
                f"conda activate {conda_env}",
                "",
            ]
        )
    module_loads = _as_string_list(
        slurm_cfg.get("module_loads"), key="slurm.module_loads"
    )
    if module_loads:
        if bool(slurm_cfg.get("module_purge", True)):
            lines.append("module purge")
        for module in module_loads:
            lines.append(f"module load {module}")
        lines.append("")
    env = slurm_cfg.get("env", {})
    if env is not None and not isinstance(env, dict):
        raise ValueError("slurm.env must be a mapping")
    for key, value in (env or {}).items():
        lines.append(f"export {key}={value}")
    lines.extend(
        [
            'export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}',
            "",
            f'cd "{working_dir}"',
            'CONFIG_PATH="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SWEEP_DIR/configs.txt")"',
            'echo "[preflight] host=$(hostname) job_id=${SLURM_JOB_ID:-n/a} array_task=${SLURM_ARRAY_TASK_ID:-n/a}"',
            'echo "[preflight] sweep_dir=$SWEEP_DIR"',
            'echo "[preflight] working_dir=$PWD"',
            'echo "[preflight] config_path=$CONFIG_PATH"',
            "nvidia-smi || true",
            "",
            'PIPELINE_CMD=(python -m walrus_tusk.cli.finetune --config "$CONFIG_PATH")',
            'echo "[launch] ${PIPELINE_CMD[*]}"',
            '"${PIPELINE_CMD[@]}"',
            "",
        ]
    )
    return "\n".join(lines)


def build_sweep(
    *,
    base_config_path: str | Path,
    sweep_config_path: str | Path,
    output_dir: str | Path,
    working_dir: str | Path | None = None,
) -> SweepBuildResult:
    base_config_path = Path(base_config_path).expanduser().resolve()
    sweep_config_path = Path(sweep_config_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    working_dir_path = (
        Path(working_dir).expanduser().resolve()
        if working_dir
        else Path.cwd().resolve()
    )

    base_cfg = _load_yaml(base_config_path)
    sweep_cfg = _load_yaml(sweep_config_path)
    sweep_name = str(sweep_cfg.get("name") or output_dir.name)
    method = str(sweep_cfg.get("method", "grid"))
    if method != "grid":
        raise ValueError(f"Unsupported sweep method {method!r}; only 'grid' is implemented")
    parameters = sweep_cfg.get("parameters", {})
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Sweep config must define a non-empty 'parameters' mapping")
    fixed = sweep_cfg.get("fixed", {})
    if fixed is None:
        fixed = {}
    if not isinstance(fixed, dict):
        raise ValueError("Sweep config field 'fixed' must be a mapping")

    base_experiment = base_cfg.get("experiment", {})
    if not isinstance(base_experiment, dict):
        raise ValueError("Base config field 'experiment' must be a mapping")
    base_name = str(base_experiment.get("name", "walrus_finetune"))
    base_output_dir = base_experiment.get("output_dir", "./outputs/walrus_tusk")

    output_dir.mkdir(parents=True, exist_ok=True)
    configs_dir = output_dir / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(base_config_path, output_dir / "base_config.yaml")
    shutil.copyfile(sweep_config_path, output_dir / "sweep.yaml")

    trials: list[TrialSpec] = []
    for index, parameter_overrides in enumerate(_grid(parameters)):
        trial_id = f"trial_{index:03d}"
        merged_overrides = {**fixed, **parameter_overrides}
        trial_cfg = apply_dotted_overrides(base_cfg, merged_overrides)
        experiment_name = _trial_name(base_name, sweep_name, trial_id, parameter_overrides)
        output_dir_value = _join_output_dir(base_output_dir, sweep_name, trial_id)
        trial_cfg.setdefault("experiment", {})
        if not isinstance(trial_cfg["experiment"], dict):
            raise ValueError("Trial config field 'experiment' must be a mapping")
        trial_cfg["experiment"]["name"] = experiment_name
        trial_cfg["experiment"]["output_dir"] = output_dir_value
        trial_cfg.setdefault("runtime", {})
        if not isinstance(trial_cfg["runtime"], dict):
            raise ValueError("Trial config field 'runtime' must be a mapping")
        trial_cfg["runtime"].setdefault("wandb_group", sweep_name)
        trial_tags = trial_cfg["runtime"].setdefault("wandb_tags", [])
        if isinstance(trial_tags, list):
            for tag in ("sweep", sweep_name, trial_id):
                if tag not in trial_tags:
                    trial_tags.append(tag)
        config_path = configs_dir / f"{trial_id}.yaml"
        write_yaml(config_path, trial_cfg)
        trials.append(
            TrialSpec(
                trial_id=trial_id,
                config_path=config_path,
                experiment_name=experiment_name,
                output_dir=output_dir_value,
                overrides=parameter_overrides,
            )
        )

    trial_tuple = tuple(trials)
    manifest_path = output_dir / "manifest.jsonl"
    configs_list_path = output_dir / "configs.txt"
    submit_script_path = output_dir / "submit_array.sh"
    _write_manifest(manifest_path, trial_tuple)
    configs_list_path.write_text(
        "".join(f"{trial.config_path}\n" for trial in trial_tuple),
        encoding="utf-8",
    )
    slurm_cfg = sweep_cfg.get("slurm", {})
    if slurm_cfg is None:
        slurm_cfg = {}
    if not isinstance(slurm_cfg, dict):
        raise ValueError("Sweep config field 'slurm' must be a mapping")
    script = _render_slurm_script(
        sweep_name=sweep_name,
        trial_count=len(trial_tuple),
        slurm_cfg=slurm_cfg,
        working_dir=working_dir_path,
    )
    submit_script_path.write_text(script, encoding="utf-8")
    submit_script_path.chmod(0o755)

    return SweepBuildResult(
        name=sweep_name,
        output_dir=output_dir,
        trial_count=len(trial_tuple),
        manifest_path=manifest_path,
        configs_list_path=configs_list_path,
        submit_script_path=submit_script_path,
        trial_specs=trial_tuple,
    )

from __future__ import annotations

import json
from pathlib import Path

import yaml

from walrus_tusk.core.sweeps import apply_dotted_overrides, build_sweep


def test_apply_dotted_overrides_creates_nested_values() -> None:
    payload = {"training": {"learning_rate": 0.1}, "runtime": {}}

    result = apply_dotted_overrides(
        payload,
        {
            "training.grad_acc_steps": 4,
            "walrus_overrides.optimizer.weight_decay": 1.0e-4,
        },
    )

    assert result["training"]["learning_rate"] == 0.1
    assert result["training"]["grad_acc_steps"] == 4
    assert result["walrus_overrides"]["optimizer"]["weight_decay"] == 1.0e-4
    assert "walrus_overrides" not in payload


def test_build_sweep_writes_trial_configs_manifest_and_slurm(tmp_path: Path) -> None:
    base_cfg = {
        "base_config": "walrus_local_tiny",
        "experiment": {"name": "iceflow_demo", "output_dir": "./outputs/260529-1026"},
        "training": {
            "batch_size": 2,
            "learning_rate": 3.0e-4,
            "grad_acc_steps": 1,
            "n_steps_input": 8,
        },
        "runtime": {"wandb": True, "wandb_project_name": "iceflow"},
        "walrus_overrides": {"trainer": {"enable_amp": True}},
    }
    sweep_cfg = {
        "name": "smoke_lr_accum",
        "method": "grid",
        "parameters": {
            "training.learning_rate": [1.0e-4, 2.0e-4],
            "training.grad_acc_steps": [1, 2],
        },
        "fixed": {"training.batch_size": 1},
        "slurm": {
            "account": "test_account",
            "array_max_parallel": 2,
            "conda_env": "walrus-tusk",
            "module_loads": ["gcc"],
        },
    }
    base_path = tmp_path / "base.yaml"
    sweep_path = tmp_path / "sweep.yaml"
    base_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    sweep_path.write_text(yaml.safe_dump(sweep_cfg), encoding="utf-8")

    result = build_sweep(
        base_config_path=base_path,
        sweep_config_path=sweep_path,
        output_dir=tmp_path / "generated",
        working_dir=tmp_path / "project",
    )

    assert result.trial_count == 4
    assert result.manifest_path.exists()
    assert result.configs_list_path.exists()
    assert result.submit_script_path.exists()

    configs = result.configs_list_path.read_text(encoding="utf-8").splitlines()
    assert len(configs) == 4
    assert all(Path(path).is_absolute() for path in configs)

    first_cfg = yaml.safe_load(Path(configs[0]).read_text(encoding="utf-8"))
    assert first_cfg["training"]["batch_size"] == 1
    assert first_cfg["training"]["learning_rate"] == 1.0e-4
    assert first_cfg["training"]["grad_acc_steps"] == 1
    assert first_cfg["experiment"]["name"].startswith(
        "iceflow_demo_smoke_lr_accum_trial_000"
    )
    assert first_cfg["experiment"]["output_dir"] == (
        "outputs/260529-1026/sweeps/smoke_lr_accum/trial_000"
    )
    assert first_cfg["runtime"]["wandb_group"] == "smoke_lr_accum"
    assert "trial_000" in first_cfg["runtime"]["wandb_tags"]

    manifest_rows = [
        json.loads(line)
        for line in result.manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    assert manifest_rows[0]["trial_id"] == "trial_000"
    assert manifest_rows[0]["overrides"] == {
        "training.grad_acc_steps": 1,
        "training.learning_rate": 1.0e-4,
    }

    script = result.submit_script_path.read_text(encoding="utf-8")
    assert "#SBATCH --array=0-3%2" in script
    assert "#SBATCH --account=test_account" in script
    assert "conda activate walrus-tusk" in script
    assert "module load gcc" in script
    assert f'cd "{tmp_path / "project"}"' in script
    assert "python -m walrus_tusk.cli.finetune" in script

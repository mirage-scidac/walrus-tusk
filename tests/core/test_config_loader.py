from pathlib import Path

import yaml

from walrus_tusk.core.config import load_experiment_config


def test_config_loader_finds_package_base_and_merges_user_config(tmp_path: Path) -> None:
    cfg = {
        "base_config": "walrus_local_tiny",
        "experiment": {"name": "unit_exp", "output_dir": str(tmp_path / "out")},
        "dataset": {
            "dataset_id": "thermal_demo_v1",
            "local_cache_dir": str(tmp_path / "cache"),
            "channel_metadata": {
                "variable_field_names": ["temperature"],
                "constant_field_names": ["density", "pressure"],
            },
        },
        "training": {"batch_size": 3, "max_epochs": 2},
        "walrus_overrides": {"optimizer": {"lr": 0.123}},
    }
    cfg_path = tmp_path / "experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    resolved = load_experiment_config(cfg_path)

    assert resolved.base_config_name == "walrus_local_tiny"
    assert resolved.base_config_path.exists()
    assert resolved.experiment_cfg["training"]["batch_size"] == 3
    assert resolved.walrus_cfg.optimizer.lr == 0.123
    assert resolved.experiment_dir == (tmp_path / "out" / "unit_exp").resolve()

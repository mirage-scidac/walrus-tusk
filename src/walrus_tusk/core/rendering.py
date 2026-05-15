from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from walrus_tusk.core.config import ResolvedExperimentConfig, load_experiment_config
from walrus_tusk.core.training_adapter import (
    build_walrus_training_config,
    write_run_artifacts,
)


@dataclass(frozen=True)
class RenderedWalrusConfig:
    """The fully rendered Walrus config and the provenance needed to use it."""

    resolved: ResolvedExperimentConfig
    walrus_cfg: DictConfig
    adapter_metadata: dict[str, Any]
    old_field_index_map: dict[str, int]
    report: dict[str, Any] | None = None


def select_distribution(
    *,
    experiment_cfg: dict[str, Any],
    distribution: str | None,
) -> str:
    runtime_cfg = experiment_cfg.get("runtime", {})
    if distribution is not None:
        return distribution
    if isinstance(runtime_cfg, dict):
        return str(runtime_cfg.get("distribution", "local"))
    return "local"


def render_walrus_config(
    *,
    config_path: str | Path,
    distribution: str | None = None,
    max_train_steps: int | None = None,
    write_artifacts: bool = True,
    extra_effective_config_path: str | Path | None = None,
) -> RenderedWalrusConfig:
    """Render a walrus-tusk experiment YAML into the Walrus config Trainer consumes."""

    resolved = load_experiment_config(config_path)
    selected_distribution = select_distribution(
        experiment_cfg=resolved.experiment_cfg,
        distribution=distribution,
    )
    walrus_cfg, adapter_metadata, old_field_map = build_walrus_training_config(
        resolved=resolved,
        distribution=selected_distribution,
        max_train_steps=max_train_steps,
    )
    report = None
    if write_artifacts:
        report = write_run_artifacts(
            resolved=resolved,
            walrus_cfg=walrus_cfg,
            adapter_metadata=adapter_metadata,
            checkpoint_path=None,
            dry_run=True,
        )
    if extra_effective_config_path is not None:
        output_path = Path(extra_effective_config_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(walrus_cfg, output_path)
    return RenderedWalrusConfig(
        resolved=resolved,
        walrus_cfg=walrus_cfg,
        adapter_metadata=adapter_metadata,
        old_field_index_map=old_field_map,
        report=report,
    )

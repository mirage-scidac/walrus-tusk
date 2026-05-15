from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


CONFIG_ROOT = Path(__file__).resolve().parent / "configs"
BASE_CONFIG_ROOT = CONFIG_ROOT / "base"


@dataclass(frozen=True)
class ResolvedExperimentConfig:
    """User config merged with a package-owned Walrus base config."""

    user_config_path: Path
    base_config_name: str
    base_config_path: Path
    experiment_cfg: dict[str, Any]
    walrus_cfg: DictConfig
    experiment_dir: Path
    effective_config_path: Path
    restart_config_path: Path
    manifest_path: Path
    report_path: Path
    effective_config_hash: str


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for walrus-tusk configs.") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config {path}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_base_config_path(base_config: str | None) -> Path:
    name = (base_config or "extended_config").strip()
    path = Path(name)
    if path.suffix:
        candidate = path.expanduser().resolve()
    else:
        candidate = (BASE_CONFIG_ROOT / f"{name}.yaml").resolve()
    if not candidate.exists():
        known = ", ".join(sorted(p.stem for p in BASE_CONFIG_ROOT.glob("*.yaml")))
        raise FileNotFoundError(f"Unknown base_config '{name}'. Known package bases: {known}")
    return candidate


def _experiment_overrides(user_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in user_cfg.items()
        if k not in {"base_config", "walrus", "walrus_overrides"}
    }


def _build_experiment_dir(cfg: dict[str, Any]) -> Path:
    experiment_cfg = cfg.get("experiment", {})
    if not isinstance(experiment_cfg, dict):
        raise ValueError("Config field 'experiment' must be a mapping")
    output_dir = Path(str(experiment_cfg.get("output_dir", "./outputs/walrus_tusk"))).expanduser()
    name = str(experiment_cfg.get("name", "walrus_finetune"))
    return (output_dir / name).resolve()


def _config_hash(cfg: DictConfig) -> str:
    text = OmegaConf.to_yaml(cfg, resolve=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_experiment_config(config_path: str | Path) -> ResolvedExperimentConfig:
    """Load the one user YAML and merge it onto a central Walrus base config."""

    user_config_path = Path(config_path).expanduser().resolve()
    user_cfg = _load_yaml(user_config_path)
    base_config_name = str(user_cfg.get("base_config", "extended_config"))
    base_config_path = resolve_base_config_path(base_config_name)
    base_cfg = _load_yaml(base_config_path)

    # The merged experiment config intentionally keeps user-facing sections such as
    # dataset/model/training/runtime separate from the Walrus base config.
    experiment_cfg = deep_merge({}, _experiment_overrides(user_cfg))
    walrus_overrides = user_cfg.get("walrus_overrides", user_cfg.get("walrus", {}))
    if walrus_overrides is None:
        walrus_overrides = {}
    if not isinstance(walrus_overrides, dict):
        raise ValueError("Config field 'walrus'/'walrus_overrides' must be a mapping")
    walrus_cfg = OmegaConf.create(deep_merge(base_cfg, walrus_overrides))
    experiment_dir = _build_experiment_dir(experiment_cfg)
    effective_config_path = experiment_dir / "effective_config.yaml"
    restart_config_path = experiment_dir / "restart_config.yaml"
    manifest_path = experiment_dir / "walrus_tusk_manifest.yaml"
    report_path = experiment_dir / "finetune_report.json"
    return ResolvedExperimentConfig(
        user_config_path=user_config_path,
        base_config_name=base_config_path.stem,
        base_config_path=base_config_path,
        experiment_cfg=experiment_cfg,
        walrus_cfg=walrus_cfg,
        experiment_dir=experiment_dir,
        effective_config_path=effective_config_path,
        restart_config_path=restart_config_path,
        manifest_path=manifest_path,
        report_path=report_path,
        effective_config_hash=_config_hash(walrus_cfg),
    )


def write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required for walrus-tusk configs.") from exc
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

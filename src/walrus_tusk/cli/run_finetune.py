from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.rendering import render_walrus_config
from walrus_tusk.core.training_adapter import (
    run_walrus_dry_run,
    run_walrus_training,
)


def _log(message: str) -> None:
    print(f"[finetune] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Run Walrus fine-tuning")
    parser.add_argument("--config", required=True, help="Single walrus-tusk experiment YAML")
    parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_finetune(
    *,
    config_path: Path,
    distribution: str | None = None,
    max_train_steps: int | None = None,
    dry_run: bool = False,
) -> dict:
    rendered = render_walrus_config(
        config_path=config_path,
        distribution=distribution,
        max_train_steps=max_train_steps,
    )
    resolved = rendered.resolved
    _log(f"loaded user config: {resolved.user_config_path}")
    _log(f"using base config: {resolved.base_config_path}")
    if dry_run:
        _log("validated config without instantiating the model")
        return run_walrus_dry_run(
            resolved=resolved,
            walrus_cfg=rendered.walrus_cfg,
            adapter_metadata=rendered.adapter_metadata,
        )
    _log("handing off to Walrus Trainer")
    return run_walrus_training(
        resolved=resolved,
        walrus_cfg=rendered.walrus_cfg,
        adapter_metadata=rendered.adapter_metadata,
        old_field_index_map=rendered.old_field_index_map,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = run_finetune(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        dry_run=args.dry_run,
    )
    print("Fine-tuning complete")
    for key in ("checkpoint_path", "manifest_path", "effective_config_path", "restart_config_path", "report_path"):
        print(f"{key}: {result.get(key)}")


if __name__ == "__main__":
    main()

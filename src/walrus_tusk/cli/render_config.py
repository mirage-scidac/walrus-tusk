from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.rendering import render_walrus_config


def _log(message: str) -> None:
    print(f"[render-config] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Render a walrus-tusk config to Walrus YAML")
    parser.add_argument("--config", required=True, help="Single walrus-tusk experiment YAML")
    parser.add_argument("--distribution", default=None, choices=["local", "ddp", "fsdp", "hsdp"])
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument(
        "--output",
        default=None,
        help="Optional extra path for a copy of the rendered effective Walrus config",
    )
    return parser


def render_config(
    *,
    config_path: Path,
    distribution: str | None = None,
    max_train_steps: int | None = None,
    output: Path | None = None,
) -> dict:
    rendered = render_walrus_config(
        config_path=config_path,
        distribution=distribution,
        max_train_steps=max_train_steps,
        extra_effective_config_path=output,
    )
    resolved = rendered.resolved
    _log(f"loaded user config: {resolved.user_config_path}")
    _log(f"using base config: {resolved.base_config_path}")
    _log(f"wrote effective config: {resolved.effective_config_path}")
    if output is not None:
        _log(f"wrote extra effective config: {output.expanduser().resolve()}")
    return rendered.report or {
        "effective_config_path": str(resolved.effective_config_path),
        "restart_config_path": str(resolved.restart_config_path),
        "manifest_path": str(resolved.manifest_path),
        "report_path": str(resolved.report_path),
    }


def main() -> None:
    args = build_parser().parse_args()
    result = render_config(
        config_path=Path(args.config),
        distribution=args.distribution,
        max_train_steps=args.max_train_steps,
        output=Path(args.output) if args.output is not None else None,
    )
    print("Config render complete")
    for key in ("manifest_path", "effective_config_path", "restart_config_path", "report_path"):
        print(f"{key}: {result.get(key)}")


if __name__ == "__main__":
    main()

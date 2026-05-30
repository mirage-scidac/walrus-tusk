from __future__ import annotations

import argparse
from pathlib import Path

from walrus_tusk.core.sweeps import build_sweep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Generate concrete walrus-tusk configs for a sweep")
    parser.add_argument("--base-config", required=True, help="Base experiment YAML")
    parser.add_argument("--sweep-config", required=True, help="Sweep definition YAML")
    parser.add_argument("--output-dir", required=True, help="Directory for generated sweep files")
    parser.add_argument(
        "--working-dir",
        default=None,
        help="Directory where SLURM jobs should run; defaults to the current directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = build_sweep(
        base_config_path=Path(args.base_config),
        sweep_config_path=Path(args.sweep_config),
        output_dir=Path(args.output_dir),
        working_dir=Path(args.working_dir) if args.working_dir else None,
    )
    print(f"[sweep] name={result.name}")
    print(f"[sweep] trials={result.trial_count}")
    print(f"[sweep] output_dir={result.output_dir}")
    print(f"[sweep] manifest={result.manifest_path}")
    print(f"[sweep] configs={result.configs_list_path}")
    print(f"[sweep] submit_script={result.submit_script_path}")
    print(f"[sweep] submit with: sbatch {result.submit_script_path}")


if __name__ == "__main__":
    main()

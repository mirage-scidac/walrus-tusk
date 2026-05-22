from __future__ import annotations

from pathlib import Path


def _latest_prediction_dump(dump_dir: Path) -> Path:
    candidates = sorted(
        dump_dir.glob("ypred_*.npy"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No ypred_*.npy dumps found in {dump_dir}")
    return candidates[0]


def _latest_walrus_prediction_dump(rollout_output_dir: Path) -> Path | None:
    candidates = sorted(
        rollout_output_dir.glob("viz/**/full_trajectory_dumps/ypred_*.npy"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _matching_reference_dump(ypred_path: Path) -> Path:
    if not ypred_path.name.startswith("ypred_"):
        raise ValueError(f"Cannot infer yref path from non-ypred file: {ypred_path}")
    yref_path = ypred_path.with_name("yref_" + ypred_path.name[len("ypred_"):])
    if not yref_path.exists():
        raise FileNotFoundError(f"Matching yref dump not found: {yref_path}")
    return yref_path

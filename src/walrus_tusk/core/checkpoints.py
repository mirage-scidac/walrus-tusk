from __future__ import annotations

from pathlib import Path


def normalize_checkpoint_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.is_dir():
        return resolved
    if resolved.name == "full_checkpoint.pt":
        return resolved.parent
    raise ValueError(
        "checkpoint_path must be a Walrus checkpoint directory or full_checkpoint.pt"
    )


def validate_checkpoint_dir(path: Path) -> None:
    metadata = path / "metadata.pt"
    if not metadata.exists():
        raise FileNotFoundError(f"Checkpoint directory is missing metadata.pt: {path}")
    if not (path / "full_checkpoint.pt").exists() and not (path / ".metadata").exists():
        raise FileNotFoundError(
            "Checkpoint directory must contain full_checkpoint.pt or DCP .metadata: "
            f"{path}"
        )

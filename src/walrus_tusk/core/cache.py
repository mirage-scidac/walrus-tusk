from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CacheLayout:
    """Storage layout for reusable local data caches."""

    snapshot_dir: Path
    converted_dir: Path


def default_cache_layout(base_dir: str | Path) -> CacheLayout:
    root = Path(base_dir).expanduser().resolve()
    return CacheLayout(
        snapshot_dir=root / "snapshots",
        converted_dir=root / "converted",
    )
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    """Descriptor for one phase-field dataset entry."""

    dataset_id: str
    hf_repo_id: str
    phase_family: str
    material: str
    loading: str
    relative_path: str


def default_phase_field_registry() -> dict[str, DatasetSpec]:
    """Return initial registry entries.

    The first demo targets steel + horizontal loading but the registry shape is
    intentionally extensible for additional datasets.
    """

    steel_horizontal = DatasetSpec(
        dataset_id="phase_field_steel_horizontal_v1",
        hf_repo_id="smartFRACs/material_fracturing",
        phase_family="PHASE-FIELD",
        material="steel",
        loading="horizontal_bc",
        relative_path="PHASE-FIELD/steel/horizontal_bc",
    )
    return {steel_horizontal.dataset_id: steel_horizontal}


def get_dataset_spec(
    dataset_id: str,
    registry: dict[str, DatasetSpec] | None = None,
) -> DatasetSpec:
    available = registry or default_phase_field_registry()
    if dataset_id not in available:
        known = ", ".join(sorted(available.keys()))
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Known dataset ids: {known}")
    return available[dataset_id]


def resolve_snapshot_dataset_dir(snapshot_root: str | Path, spec: DatasetSpec) -> Path:
    root = Path(snapshot_root).expanduser().resolve()
    return root / spec.relative_path
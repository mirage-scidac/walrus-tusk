from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FieldDatasetMetadata:
    """Minimal metadata object for walrus-tuskyle rollout inference."""

    dataset_name: str
    n_spatial_dims: int
    field_names: dict[int, list[str]]
    constant_field_names: dict[int, list[str]]
    scalar_names: list[str]
    boundary_condition_types: list[str]
    spatial_resolution: tuple[int, ...]
    grid_type: str = "cartesian"
    constant_scalar_names: list[str] = field(default_factory=list)

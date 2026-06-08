from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Iterable

import numpy as np


@dataclass(frozen=True)
class RolloutRequest:
    """Input bundle for global-local style autoregressive rollout.

    Inputs are schema-driven and must align with channel metadata ordering.
    """

    n_steps: int
    input_fields: Any
    constant_fields: Any
    variable_field_names: tuple[str, ...]
    constant_field_names: tuple[str, ...]
    return_fields: Optional[tuple[str, ...]] = None
    include_auxiliary_fields: bool = False


def resolve_return_fields(
    request_return_fields: Optional[Iterable[str]],
    *,
    variable_field_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Resolve which fields should be returned for a rollout.

    Resolution order:
    1. Explicit `request_return_fields` if provided.
    2. `variable_field_names` from schema/manifest if provided (all predicted channels).
    3. Raise if neither source declares return fields.
    """
    if request_return_fields:
        return tuple(request_return_fields)
    if variable_field_names:
        return tuple(variable_field_names)
    raise ValueError(
        "Rollout return fields could not be resolved; provide outputs.return_fields "
        "or a schema/manifest with variable_field_names."
    )


@dataclass
class RolloutResult:
    """Typed rollout output with optional dict conversion."""

    fields: dict[str, Any] | None = None
    auxiliary: dict[str, Any] | None = None
    references: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

    def __getitem__(self, field_name: str) -> Any:
        if not self.fields or field_name not in self.fields:
            raise KeyError(field_name)
        return self.fields[field_name]

    def __contains__(self, field_name: object) -> bool:
        return bool(self.fields and field_name in self.fields)

    def __iter__(self):
        return iter(self.fields or {})

    def keys(self):
        return (self.fields or {}).keys()

    def values(self):
        return (self.fields or {}).values()

    def items(self):
        return (self.fields or {}).items()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.fields:
            out.update(self.fields)
        if self.auxiliary:
            out["auxiliary"] = self.auxiliary
        if self.references:
            out["references"] = self.references
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    def save_compare_dumps(
        self,
        output_dir: str | Path,
        *,
        prefix: str = "hdf5_sample",
    ) -> dict[str, Path]:
        if not self.fields:
            raise ValueError("Cannot save comparison dumps without prediction fields.")
        root = Path(output_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        ypred_path = root / f"ypred_{prefix}.npy"
        np.save(ypred_path, _stack_field_mapping(self.fields))
        paths = {"ypred": ypred_path}
        if self.references:
            reference_fields = {
                name: value
                for name, value in self.references.items()
                if not name.startswith("_")
            }
            if reference_fields:
                yref_path = root / f"yref_{prefix}.npy"
                np.save(yref_path, _stack_field_mapping(reference_fields))
                paths["yref"] = yref_path
        return paths

    def create_visuals(
        self,
        *,
        output_dir: str | Path,
        field: str,
        formats: Iterable[str] = ("mp4",),
        prefix: str = "hdf5_sample",
        sample_index: int = 0,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        image_output_dir: str | Path | None = None,
    ) -> list[Path]:
        if not self.references:
            raise ValueError("Cannot create comparison visuals without reference fields.")
        if not self.fields or field not in self.fields:
            raise ValueError(f"Prediction field not found: {field}")
        field_names = list(self.fields.keys())
        channel_index = field_names.index(field)
        paths = self.save_compare_dumps(output_dir, prefix=prefix)
        if "yref" not in paths:
            raise ValueError("Cannot create comparison visuals without a yref dump.")
        from walrus_tusk import render_rollout_video

        rendered: list[Path] = []
        for fmt in sorted({str(fmt).lower() for fmt in formats}):
            output_path = paths["ypred"].with_name(
                f"{paths['ypred'].stem}_{field}_comparison.{fmt}"
            )
            rendered.append(
                render_rollout_video(
                    ypred_path=paths["ypred"],
                    yref_path=paths["yref"],
                    output_path=output_path,
                    sample_index=sample_index,
                    channel_index=channel_index,
                    start=start,
                    stop=stop,
                    stride=stride,
                    image_output_dir=(
                        Path(image_output_dir) / fmt
                        if image_output_dir is not None
                        else None
                    ),
                )
            )
        return rendered


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _stack_field_mapping(fields: dict[str, Any]) -> np.ndarray:
    arrays = []
    for value in fields.values():
        array = _as_numpy(value)
        arrays.append(array[..., None] if array.ndim >= 2 else array.reshape(1, 1, 1))
    return np.concatenate(arrays, axis=-1)

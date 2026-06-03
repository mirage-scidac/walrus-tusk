from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.dataset import FieldDatasetMetadata


@dataclass(frozen=True)
class HDF5Layout:
    """Schema-level description for reading predictor samples from HDF5."""

    variable_field_paths: dict[str, str] = field(default_factory=dict)
    constant_field_paths: dict[str, str] = field(default_factory=dict)
    reference_field_paths: dict[str, str] | None = None
    id_dataset: str | None = None
    sample_axis: int | None = 0
    time_axis: int = 1
    dataset_name: str | None = None
    boundary_condition_types: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> "HDF5Layout":
        variable_paths = payload.get("variable_field_paths") or payload.get("variable_fields") or {}
        constant_paths = payload.get("constant_field_paths") or payload.get("constant_fields") or {}
        reference_paths = payload.get("reference_field_paths") or payload.get("references") or {}
        return cls(
            variable_field_paths={
                str(k): str(v) for k, v in variable_paths.items()
            },
            constant_field_paths={
                str(k): str(v) for k, v in constant_paths.items()
            },
            reference_field_paths=(
                {str(k): str(v) for k, v in reference_paths.items()}
                if reference_paths
                else None
            ),
            id_dataset=payload.get("id_dataset"),
            sample_axis=payload.get("sample_axis", 0),
            time_axis=int(payload.get("time_axis", 1)),
            dataset_name=payload.get("dataset_name"),
            boundary_condition_types=(
                tuple(str(v) for v in payload["boundary_condition_types"])
                if payload.get("boundary_condition_types") is not None
                else None
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HDF5Layout":
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyYAML is required to load HDF5 layout files.") from exc
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected mapping at root of HDF5 layout: {path}")
        hdf5_payload = payload.get("hdf5", payload)
        if not isinstance(hdf5_payload, dict):
            raise ValueError(f"Expected hdf5 mapping in layout: {path}")
        return cls.from_mapping(hdf5_payload)


@dataclass(frozen=True)
class PredictionSample:
    input_fields: np.ndarray
    n_steps: int
    variable_field_names: tuple[str, ...]
    constant_field_names: tuple[str, ...] = ()
    constant_fields: np.ndarray | None = None
    reference_fields: dict[str, np.ndarray] | None = None
    metadata: FieldDatasetMetadata | None = None
    field_indices: np.ndarray | None = None
    boundary_conditions: np.ndarray | None = None
    sample_index: int | None = None
    sample_id: str | None = None
    start_step: int | None = None


class DatasetSelector:
    """Domain-agnostic selector for file-backed predictor samples."""

    def __init__(
        self,
        *,
        source: str | Path,
        layout: HDF5Layout | dict[str, Any] | str | Path | None = None,
    ) -> None:
        self.source = Path(source).expanduser().resolve()
        self.layout = self._resolve_layout(layout)

    @classmethod
    def from_hdf5(
        cls,
        path: str | Path,
        layout: HDF5Layout | dict[str, Any] | str | Path | None = None,
    ) -> "DatasetSelector":
        return cls(source=path, layout=layout)

    def discover_fields(self) -> tuple[str, ...]:
        return tuple(self.layout.variable_field_paths)

    def discover_constants(self) -> tuple[str, ...]:
        return tuple(self.layout.constant_field_paths)

    def sample_count(self) -> int:
        with self._open_hdf5() as handle:
            sample_counts = [
                self._sample_count_for_dataset(handle[path])
                for path in self.layout.variable_field_paths.values()
            ]
        if not sample_counts:
            raise ValueError("HDF5 layout must define at least one variable field.")
        if len(set(sample_counts)) != 1:
            raise ValueError(f"Variable field sample counts differ: {sample_counts}")
        return sample_counts[0]

    def sample_ids(self) -> list[str]:
        if self.layout.id_dataset is None:
            return [str(i) for i in range(self.sample_count())]
        with self._open_hdf5() as handle:
            raw_ids = np.asarray(handle[self.layout.id_dataset])
        return [self._decode_id(value) for value in raw_ids]

    def select(
        self,
        *,
        index: int | None = None,
        sample_id: str | None = None,
        input_steps: int,
        n_steps: int | None = None,
        start_step: int | None = None,
        fields: Iterable[str] | None = None,
        constants: Iterable[str] | None = None,
    ) -> PredictionSample:
        if (index is None) == (sample_id is None):
            raise ValueError("Provide exactly one of index or sample_id.")
        resolved_index = self._index_for_id(sample_id) if sample_id is not None else int(index)
        count = self.sample_count()
        if resolved_index < 0 or resolved_index >= count:
            raise IndexError(f"sample index {resolved_index} is out of range for {count} samples")
        if input_steps < 1:
            raise ValueError("input_steps must be >= 1")
        if n_steps is not None and n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        resolved_start_step = int(input_steps - 1 if start_step is None else start_step)
        input_start = resolved_start_step - input_steps + 1
        if input_start < 0:
            raise ValueError(
                f"start_step={resolved_start_step} does not leave enough history for "
                f"input_steps={input_steps}"
            )

        selected_fields = tuple(fields or self.layout.variable_field_paths.keys())
        selected_constants = tuple(constants or self.layout.constant_field_paths.keys())
        variable_arrays = self._read_fields(
            self.layout.variable_field_paths,
            selected_fields,
            sample_index=resolved_index,
        )
        constant_arrays = self._read_fields(
            self.layout.constant_field_paths,
            selected_constants,
            sample_index=resolved_index,
            allow_empty=True,
        )
        reference_arrays = (
            self._read_fields(
                self.layout.reference_field_paths,
                selected_fields,
                sample_index=resolved_index,
            )
            if self.layout.reference_field_paths
            else None
        )

        full_variables = self._stack_fields(variable_arrays)
        trajectory_steps = int(full_variables.shape[1])
        resolved_n_steps = (
            trajectory_steps - resolved_start_step - 1
            if n_steps is None
            else int(n_steps)
        )
        if resolved_n_steps < 1:
            raise ValueError(
                f"No prediction steps remain after start_step={resolved_start_step} "
                f"for trajectory length {trajectory_steps}"
            )
        input_fields = self._slice_time(
            full_variables,
            start=input_start,
            stop=resolved_start_step + 1,
        )
        references = None
        if reference_arrays is not None:
            references = {
                name: self._slice_time(
                    self._normalize_field_array(array)[None, ...],
                    start=resolved_start_step + 1,
                    stop=resolved_start_step + 1 + resolved_n_steps,
                )[..., 0]
                for name, array in reference_arrays.items()
            }

        constants_array = self._stack_fields(constant_arrays) if constant_arrays else None
        metadata = self._metadata_for(input_fields, selected_fields, selected_constants)
        resolved_sample_id = sample_id
        if resolved_sample_id is None and self.layout.id_dataset is not None:
            resolved_sample_id = self.sample_ids()[resolved_index]
        return PredictionSample(
            input_fields=input_fields,
            variable_field_names=selected_fields,
            constant_field_names=selected_constants,
            constant_fields=constants_array,
            reference_fields=references,
            metadata=metadata,
            sample_index=resolved_index,
            sample_id=resolved_sample_id,
            n_steps=resolved_n_steps,
            start_step=resolved_start_step,
        )

    def _resolve_layout(
        self,
        layout: HDF5Layout | dict[str, Any] | str | Path | None,
    ) -> HDF5Layout:
        if isinstance(layout, HDF5Layout):
            base = layout
        elif isinstance(layout, dict):
            base = HDF5Layout.from_mapping(layout)
        elif layout is None:
            base = HDF5Layout()
        else:
            base = HDF5Layout.from_yaml(layout)
        variable_paths = base.variable_field_paths or self._discover_variable_paths()
        constant_paths = base.constant_field_paths or self._discover_constant_paths(variable_paths)
        reference_paths = base.reference_field_paths
        if reference_paths is None:
            reference_paths = dict(variable_paths)
        return HDF5Layout(
            variable_field_paths=variable_paths,
            constant_field_paths=constant_paths,
            reference_field_paths=reference_paths,
            id_dataset=base.id_dataset or self._discover_id_dataset(),
            sample_axis=base.sample_axis,
            time_axis=base.time_axis,
            dataset_name=base.dataset_name or self._discover_dataset_name(),
            boundary_condition_types=base.boundary_condition_types,
        )

    def _discover_variable_paths(self) -> dict[str, str]:
        with self._open_hdf5() as handle:
            if "fields" in handle:
                return {
                    str(name): f"/fields/{name}"
                    for name, value in handle["fields"].items()
                    if hasattr(value, "shape")
                }
            if "t0_fields" in handle:
                group = handle["t0_fields"]
                names = self._attr_names(group.attrs.get("field_names"))
                return {
                    name: f"/t0_fields/{name}"
                    for name in names
                    if name in group and bool(group[name].attrs.get("time_varying", True))
                }
        raise ValueError(
            "Could not discover HDF5 variable fields. Provide a layout with "
            "variable_fields or variable_field_paths."
        )

    def _discover_constant_paths(self, variable_paths: dict[str, str]) -> dict[str, str]:
        with self._open_hdf5() as handle:
            if "constants" in handle:
                return {
                    str(name): f"/constants/{name}"
                    for name, value in handle["constants"].items()
                    if hasattr(value, "shape")
                }
            if "t0_fields" in handle:
                group = handle["t0_fields"]
                names = self._attr_names(group.attrs.get("field_names"))
                return {
                    name: f"/t0_fields/{name}"
                    for name in names
                    if name in group
                    and f"/t0_fields/{name}" not in variable_paths.values()
                    and not bool(group[name].attrs.get("time_varying", False))
                }
        return {}

    def _discover_id_dataset(self) -> str | None:
        with self._open_hdf5() as handle:
            for candidate in ("sample_ids", "sample_id", "ids"):
                if candidate in handle:
                    return f"/{candidate}"
        return None

    def _discover_dataset_name(self) -> str | None:
        with self._open_hdf5() as handle:
            raw_name = handle.attrs.get("dataset_name")
        if raw_name is None:
            return None
        return self._decode_id(raw_name)

    @staticmethod
    def _attr_names(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes)):
            return (DatasetSelector._decode_id(value),)
        return tuple(DatasetSelector._decode_id(item) for item in np.asarray(value).tolist())

    def _open_hdf5(self) -> Any:
        try:
            import h5py  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("h5py is required for HDF5 dataset selection.") from exc
        return h5py.File(self.source, "r")

    def _sample_count_for_dataset(self, dataset: Any) -> int:
        if self.layout.sample_axis is None:
            return 1
        return int(dataset.shape[int(self.layout.sample_axis)])

    def _index_for_id(self, sample_id: str | None) -> int:
        if sample_id is None:
            raise ValueError("sample_id is required")
        ids = self.sample_ids()
        try:
            return ids.index(str(sample_id))
        except ValueError as exc:
            raise KeyError(f"Sample id not found: {sample_id}") from exc

    @staticmethod
    def _decode_id(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if hasattr(value, "item"):
            return DatasetSelector._decode_id(value.item())
        return str(value)

    def _read_fields(
        self,
        paths: dict[str, str] | None,
        names: Iterable[str],
        *,
        sample_index: int,
        allow_empty: bool = False,
    ) -> dict[str, np.ndarray]:
        if not paths:
            if allow_empty:
                return {}
            raise ValueError("No HDF5 paths configured for requested fields.")
        requested = tuple(names)
        missing = [name for name in requested if name not in paths]
        if missing:
            raise KeyError(f"Fields are not present in HDF5 layout: {missing}")
        with self._open_hdf5() as handle:
            return {
                name: self._read_dataset_sample(handle[paths[name]], sample_index)
                for name in requested
            }

    def _read_dataset_sample(self, dataset: Any, sample_index: int) -> np.ndarray:
        if self.layout.sample_axis is None:
            return np.asarray(dataset)
        if "sample_varying" in dataset.attrs and not bool(dataset.attrs["sample_varying"]):
            return np.asarray(dataset)
        return np.asarray(np.take(dataset, indices=sample_index, axis=int(self.layout.sample_axis)))

    def _stack_fields(self, arrays: dict[str, np.ndarray]) -> np.ndarray:
        stacked = [self._normalize_field_array(array) for array in arrays.values()]
        return np.concatenate(stacked, axis=-1)[None, ...].astype(np.float32, copy=False)

    def _normalize_field_array(self, array: np.ndarray) -> np.ndarray:
        value = np.asarray(array, dtype=np.float32)
        if value.ndim == 0:
            value = value.reshape(1, 1, 1)
        if value.ndim == 1:
            value = value[:, None, None]
        if value.ndim >= 2 and self.layout.time_axis != 0:
            value = np.moveaxis(value, int(self.layout.time_axis) - 1, 0)
        return value[..., None]

    @staticmethod
    def _slice_time(array: np.ndarray, *, start: int, stop: int) -> np.ndarray:
        if array.shape[1] < stop:
            raise ValueError(
                f"Requested time window [{start}:{stop}] exceeds trajectory length {array.shape[1]}"
            )
        return array[:, start:stop]

    def _metadata_for(
        self,
        input_fields: np.ndarray,
        variable_field_names: Iterable[str],
        constant_field_names: Iterable[str],
    ) -> FieldDatasetMetadata:
        spatial_resolution = tuple(int(v) for v in input_fields.shape[2:-1])
        boundary_conditions = self.layout.boundary_condition_types or (
            ("OPEN",) * len(spatial_resolution)
        )
        return FieldDatasetMetadata(
            dataset_name=self.layout.dataset_name or self.source.stem,
            n_spatial_dims=len(spatial_resolution),
            field_names={0: list(variable_field_names)},
            constant_field_names={0: list(constant_field_names)},
            scalar_names=[],
            constant_scalar_names=[],
            boundary_condition_types=list(boundary_conditions),
            spatial_resolution=spatial_resolution,
        )

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.core.clean_rollout import (
    _select_grouped_well_sample,
    _uses_grouped_well_layout,
    _vector_component,
)
from walrus_tusk.core.rollout_visualization import (
    resolve_visualization_field,
    visualization_channel_index,
)


def _write_grouped(path: Path) -> np.ndarray:
    h5py = pytest.importorskip("h5py")
    scalar = np.arange(1 * 4 * 3 * 2, dtype=np.float32).reshape(1, 4, 3, 2)
    vector = np.stack([scalar + 100.0, scalar + 200.0, scalar + 300.0], axis=-1)
    with h5py.File(path, "w") as handle:
        handle.create_group("t0_fields").create_dataset("concentration", data=scalar)
        handle.create_group("t1_fields").create_dataset("velocity", data=vector)
        handle.attrs["viscosity"] = 0.25
    return vector


def test_vector_component_parsing() -> None:
    assert _vector_component("velocity_x") == ("velocity", 0)
    assert _vector_component("u_y") == ("u", 1)
    assert _vector_component("velocity_z") == ("velocity", 2)
    assert _vector_component("temperature") is None
    assert _vector_component("_x") is None


def test_grouped_well_reader_splits_any_t1_vector(tmp_path: Path) -> None:
    path = tmp_path / "sample.hdf5"
    vector = _write_grouped(path)

    assert _uses_grouped_well_layout(path)
    sample = _select_grouped_well_sample(
        path,
        input_steps=2,
        variable_field_names=("concentration", "velocity_x", "velocity_z"),
        constant_field_names=("viscosity",),
    )

    inputs = np.asarray(sample.input_fields)
    np.testing.assert_allclose(inputs[0, :, ..., 1], vector[0, :2, ..., 0])
    np.testing.assert_allclose(inputs[0, :, ..., 2], vector[0, :2, ..., 2])


def test_grouped_well_reader_reports_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "sample.hdf5"
    _write_grouped(path)

    with pytest.raises(ValueError, match="pressure"):
        _select_grouped_well_sample(
            path,
            input_steps=2,
            variable_field_names=("concentration", "pressure"),
            constant_field_names=(),
        )


def test_visualization_field_defaults_to_first_variable_field() -> None:
    manifest = {"variable_field_names": ["temperature", "pressure"]}

    assert resolve_visualization_field(manifest=manifest, visualization_field=None) == "temperature"
    assert resolve_visualization_field(manifest=manifest, visualization_field="pressure") == "pressure"
    assert visualization_channel_index(manifest=manifest, visualization_field=None) == 0
    assert visualization_channel_index(manifest=manifest, visualization_field="pressure") == 1

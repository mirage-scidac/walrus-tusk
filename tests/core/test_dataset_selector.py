from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.core.dataset_selector import DatasetSelector, HDF5Layout


def _write_hdf5(path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    damage = np.arange(2 * 6 * 3 * 4, dtype=np.float32).reshape(2, 6, 3, 4)
    density = np.stack(
        [
            np.full((3, 4), 0.5, dtype=np.float32),
            np.full((3, 4), 0.75, dtype=np.float32),
        ],
        axis=0,
    )
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_ids", data=np.asarray([b"sample-a", b"sample-b"]))
        fields = handle.create_group("fields")
        fields.create_dataset("damage", data=damage)
        constants = handle.create_group("constants")
        constants.create_dataset("density", data=density)


def _write_well_style_hdf5(path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    damage = np.arange(1 * 5 * 3 * 4, dtype=np.float32).reshape(1, 5, 3, 4)
    density = np.full((3, 4), 0.5, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.attrs["dataset_name"] = "well_unit"
        fields = handle.create_group("t0_fields")
        fields.attrs["field_names"] = ["damage", "density"]
        damage_dataset = fields.create_dataset("damage", data=damage)
        damage_dataset.attrs["sample_varying"] = True
        damage_dataset.attrs["time_varying"] = True
        density_dataset = fields.create_dataset("density", data=density)
        density_dataset.attrs["sample_varying"] = False
        density_dataset.attrs["time_varying"] = False


def test_dataset_selector_selects_hdf5_sample_by_index(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(
        path,
        HDF5Layout(
            variable_field_paths={"damage": "/fields/damage"},
            constant_field_paths={"density": "/constants/density"},
            reference_field_paths={"damage": "/fields/damage"},
            id_dataset="/sample_ids",
            dataset_name="unit_hdf5",
        ),
    )

    sample = selector.select(index=1, input_steps=2, n_steps=3)

    assert selector.sample_count() == 2
    assert selector.sample_ids() == ["sample-a", "sample-b"]
    assert sample.sample_index == 1
    assert sample.sample_id == "sample-b"
    assert sample.input_fields.shape == (1, 2, 3, 4, 1)
    assert sample.constant_fields is not None
    assert sample.constant_fields.shape == (1, 3, 4, 1)
    assert sample.reference_fields is not None
    assert sample.reference_fields["damage"].shape == (1, 3, 3, 4)
    assert sample.metadata is not None
    assert sample.metadata.dataset_name == "unit_hdf5"


def test_dataset_selector_selects_hdf5_sample_by_id(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(
        path,
        {
            "variable_fields": {"damage": "/fields/damage"},
            "constant_fields": {"density": "/constants/density"},
            "references": {"damage": "/fields/damage"},
            "id_dataset": "/sample_ids",
        },
    )

    sample = selector.select(sample_id="sample-a", input_steps=1, n_steps=2)

    assert sample.sample_index == 0
    assert sample.sample_id == "sample-a"
    np.testing.assert_array_equal(
        sample.input_fields[0, :, :, :, 0],
        np.arange(12).reshape(1, 3, 4),
    )
    assert sample.start_step == 0


def test_dataset_selector_selects_context_ending_at_start_step(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(
        path,
        {
            "variable_fields": {"damage": "/fields/damage"},
            "constant_fields": {"density": "/constants/density"},
            "references": {"damage": "/fields/damage"},
            "id_dataset": "/sample_ids",
        },
    )

    sample = selector.select(index=0, input_steps=2, start_step=3, n_steps=2)

    assert sample.start_step == 3
    np.testing.assert_array_equal(
        sample.input_fields[0, :, :, :, 0],
        np.arange(2 * 12, 4 * 12).reshape(2, 3, 4),
    )
    assert sample.reference_fields is not None
    np.testing.assert_array_equal(
        sample.reference_fields["damage"][0],
        np.arange(4 * 12, 6 * 12).reshape(2, 3, 4),
    )


def test_dataset_selector_defaults_n_steps_to_remaining_trajectory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(path)

    sample = selector.select(index=0, input_steps=2)

    assert sample.start_step == 1
    assert sample.n_steps == 4
    assert sample.reference_fields is not None
    assert sample.reference_fields["damage"].shape == (1, 4, 3, 4)


def test_dataset_selector_defaults_n_steps_from_explicit_start_step(
    tmp_path: Path,
) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(path)

    sample = selector.select(index=0, input_steps=2, start_step=3)

    assert sample.start_step == 3
    assert sample.n_steps == 2
    assert sample.reference_fields is not None
    np.testing.assert_array_equal(
        sample.reference_fields["damage"][0],
        np.arange(4 * 12, 6 * 12).reshape(2, 3, 4),
    )


def test_dataset_selector_discovers_fields_from_hdf5(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)

    selector = DatasetSelector.from_hdf5(path)
    sample = selector.select(index=0, input_steps=2, n_steps=2)

    assert selector.discover_fields() == ("damage",)
    assert selector.discover_constants() == ("density",)
    assert sample.variable_field_names == ("damage",)
    assert sample.constant_field_names == ("density",)
    assert sample.reference_fields is not None
    assert sample.reference_fields["damage"].shape == (1, 2, 3, 4)


def test_dataset_selector_discovers_well_style_t0_fields(tmp_path: Path) -> None:
    path = tmp_path / "well_style.hdf5"
    _write_well_style_hdf5(path)

    selector = DatasetSelector.from_hdf5(path)
    sample = selector.select(index=0, input_steps=2, n_steps=2)

    assert selector.discover_fields() == ("damage",)
    assert selector.discover_constants() == ("density",)
    assert sample.metadata is not None
    assert sample.metadata.dataset_name == "well_unit"
    assert sample.input_fields.shape == (1, 2, 3, 4, 1)
    assert sample.constant_fields is not None
    assert sample.constant_fields.shape == (1, 3, 4, 1)


def test_dataset_selector_rejects_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(
        path,
        HDF5Layout(variable_field_paths={"damage": "/fields/damage"}),
    )

    with pytest.raises(KeyError, match="not present"):
        selector.select(index=0, input_steps=1, n_steps=1, fields=["temperature"])


def test_dataset_selector_rejects_start_step_without_enough_history(tmp_path: Path) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(path)

    with pytest.raises(ValueError, match="does not leave enough history"):
        selector.select(index=0, input_steps=3, start_step=1, n_steps=1)


def test_dataset_selector_rejects_default_n_steps_with_no_future_frames(
    tmp_path: Path,
) -> None:
    path = tmp_path / "samples.h5"
    _write_hdf5(path)
    selector = DatasetSelector.from_hdf5(path)

    with pytest.raises(ValueError, match="No prediction steps remain"):
        selector.select(index=0, input_steps=2, start_step=5)

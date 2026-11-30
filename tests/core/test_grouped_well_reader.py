from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.core.clean_rollout import (
    _uses_grouped_well_layout,
    clean_rollout,
    well_format_without_layout_error,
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


def test_well_format_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "sample.hdf5"
    _write_grouped(path)
    assert _uses_grouped_well_layout(path)


def test_generic_rollout_refuses_well_format_without_layout(tmp_path: Path) -> None:
    """The Well-format data goes through Walrus' own dataset (well_rollout), never the generic reader."""
    path = tmp_path / "sample.hdf5"
    _write_grouped(path)
    config = tmp_path / "effective_config.yaml"
    config.write_text("{}\n")
    with pytest.raises(ValueError, match="Walrus' own dataset"):
        clean_rollout(
            checkpoint_path=tmp_path,  # never reached
            effective_config_path=config,
            dataset_path=path,
        )
    assert "--layout-path" in str(well_format_without_layout_error(path))


def test_visualization_field_defaults_to_first_variable_field() -> None:
    manifest = {"variable_field_names": ["temperature", "pressure"]}

    assert resolve_visualization_field(manifest=manifest, visualization_field=None) == "temperature"
    assert resolve_visualization_field(manifest=manifest, visualization_field="pressure") == "pressure"
    assert visualization_channel_index(manifest=manifest, visualization_field=None) == 0
    assert visualization_channel_index(manifest=manifest, visualization_field="pressure") == 1

import numpy as np

from walrus_tusk.phase_field.conversion import (
    Fake3DConfig,
    SplitConfig,
    SpatialResizeConfig,
    TimeCropConfig,
    _write_sample_hdf5,
    crop_time_series,
    maybe_fake_3d,
    parse_time_from_key,
    resize_spatial_field,
    split_for_uid,
)
from walrus_tusk.phase_field.registry import DatasetSpec


def test_fake_3d_repeat_plane_shape_and_values() -> None:
    field = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    cfg = Fake3DConfig(enabled=True, depth=3, mode="repeat_plane")
    out = maybe_fake_3d(field, cfg)

    assert out.shape == (2, 2, 3)
    assert np.allclose(out[..., 0], field)
    assert np.allclose(out[..., 1], field)
    assert np.allclose(out[..., 2], field)


def test_parse_time_from_key_handles_plain_and_step_prefixed_times() -> None:
    key_plain = "model 100195 fracture at time = 1.2000000E-04"
    key_step = "model 15941 fracture at time = 002_2.00000000e-09"
    assert np.isclose(parse_time_from_key(key_plain), 1.2e-4)
    assert np.isclose(parse_time_from_key(key_step), 2.0e-9)


def test_split_for_uid_is_deterministic() -> None:
    split = SplitConfig(train_fraction=0.9, val_fraction=0.1)
    first = split_for_uid("sample_a", split)
    second = split_for_uid("sample_a", split)
    assert first in {"train", "valid"}
    assert first == second


def test_crop_time_series_uses_later_of_index_and_time() -> None:
    damage = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
    time_values = np.asarray([0.0, 0.2, 0.4, 0.7, 1.0, 1.4], dtype=np.float32)

    cropped_damage, cropped_time, metadata = crop_time_series(
        damage,
        time_values,
        TimeCropConfig(start_index=2, start_time=0.9),
    )

    assert metadata["applied_start_index"] == 4
    assert metadata["frames_removed"] == 4
    assert cropped_damage.shape[0] == 2
    assert np.allclose(cropped_damage, damage[4:])
    assert np.allclose(cropped_time, time_values[4:])


def test_resize_spatial_field_downsamples_to_target_shape() -> None:
    field = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)

    resized = resize_spatial_field(
        field,
        SpatialResizeConfig(target_shape=(4, 4), mode="bilinear", align_corners=False),
    )

    assert resized.shape == (4, 4, 4)
    assert np.isfinite(resized).all()
    assert not np.allclose(resized, field[:, :4, :4])


def test_write_sample_hdf5_writes_constant_channels_as_fields(tmp_path) -> None:
    import h5py

    dataset_spec = DatasetSpec(
        dataset_id="phase_field_steel_horizontal_v1",
        hf_repo_id="unused",
        phase_family="PHASE-FIELD",
        material="steel",
        loading="horizontal_bc",
        relative_path="unused",
    )
    path = tmp_path / "sample.hdf5"
    damage = np.random.rand(4, 3, 2, 1).astype(np.float32)

    _write_sample_hdf5(
        output_path=path,
        uid="sample",
        dataset_spec=dataset_spec,
        damage=damage,
        derived_variable_fields={},
        variable_field_names=["damage"],
        constant_field_names=["density", "g_c"],
        constant_channel_values={"density": 0.5, "g_c": 0.6},
        time_values=np.arange(4, dtype=np.float32),
        fake_3d_cfg=Fake3DConfig(enabled=False, depth=1, mode="repeat_plane"),
    )

    with h5py.File(path, "r") as f:
        assert list(f["t0_fields"].attrs["field_names"]) == ["damage", "density", "g_c"]
        assert f["t0_fields"]["damage"].attrs["time_varying"]
        assert not f["t0_fields"]["density"].attrs["time_varying"]
        assert not f["t0_fields"]["density"].attrs["sample_varying"]
        assert f["t0_fields"]["density"].shape == damage.shape[1:]
        assert np.allclose(f["t0_fields"]["density"][:], 0.5)
        assert np.allclose(f["t0_fields"]["g_c"][:], 0.6)

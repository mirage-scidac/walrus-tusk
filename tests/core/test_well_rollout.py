"""Tests for the training-faithful Well rollout (``walrus_tusk.core.well_rollout``).

Uses a tiny The Well-format dataset written here and a dummy model that predicts a zero delta,
so the expected rollout is persistence of the last input frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from walrus_tusk.core import well_rollout as wr

N_INPUT = 3
GRID = 8


def _write_well_file(path: Path, n_frames: int, *, seed: int, with_density: bool = True) -> np.ndarray:
    """One-trajectory 2D Well file: variable ``damage``; constant ``density`` in t0_fields;
    scalar ``g_c`` only as a root attribute (not loaded by the_well)."""
    rng = np.random.default_rng(seed)
    damage = np.cumsum(rng.random((1, n_frames, GRID, GRID), dtype=np.float32) * 0.1, axis=1)
    with h5py.File(path, "w") as h:
        h.attrs.update(
            {"dataset_name": "unit", "grid_type": "cartesian", "n_spatial_dims": 2,
             "n_trajectories": 1, "simulation_parameters": [], "g_c": 2.7}
        )
        dims = h.create_group("dimensions")
        dims.attrs["spatial_dims"] = ["x", "y"]
        t = dims.create_dataset("time", data=np.arange(n_frames, dtype=np.float32))
        t.attrs.update({"sample_varying": False, "time_varying": True})
        for name in ("x", "y"):
            d = dims.create_dataset(name, data=np.linspace(0, 1, GRID, dtype=np.float32))
            d.attrs.update({"sample_varying": False, "time_varying": False})
        bcs = h.create_group("boundary_conditions")
        for name in ("x", "y"):
            g = bcs.create_group(f"{name}_open")
            g.attrs.update({"associated_dims": [name], "associated_fields": [], "bc_type": "OPEN",
                            "sample_varying": False, "time_varying": False})
            g.create_dataset("mask", data=np.zeros(GRID, dtype=bool))
        scalars = h.create_group("scalars")
        scalars.attrs["field_names"] = []
        t0 = h.create_group("t0_fields")
        t0.attrs["field_names"] = ["damage", "density"] if with_density else ["damage"]
        dd = t0.create_dataset("damage", data=damage)
        dd.attrs.update({"dim_varying": [True, True], "sample_varying": True, "time_varying": True})
        if with_density:
            dens = t0.create_dataset("density", data=np.full((GRID, GRID), 1.5, dtype=np.float32))
            dens.attrs.update({"dim_varying": [True, True], "sample_varying": False, "time_varying": False})
        for group in ("t1_fields", "t2_fields"):
            h.create_group(group).attrs["field_names"] = []
    return damage


@pytest.fixture()
def run(tmp_path: Path) -> dict:
    valid = tmp_path / "data" / "valid"
    valid.mkdir(parents=True)
    # Training split where Walrus looks for it: <well_dataset_info path>/data/train.
    train = tmp_path / "data" / "data" / "train"
    train.mkdir(parents=True)
    _write_well_file(train / "sample_0000000.hdf5", 10, seed=9)
    truth = {
        "sample_0000000.hdf5": _write_well_file(valid / "sample_0000000.hdf5", 12, seed=0),
        "sample_0000001.hdf5": _write_well_file(valid / "sample_0000001.hdf5", 9, seed=1),
    }
    cfg = {
        "data": {
            "wandb_data_name": "unit",
            "variable_field_names": ["damage"],
            # g_c is listed but never loaded (root attribute), as in the PFF damage-only runs.
            "constant_field_names": ["density", "g_c"],
            "field_index_map_override": {"damage": 0, "density": 1, "g_c": 2},
            "module_parameters": {
                "n_steps_input": N_INPUT, "n_steps_output": 1, "min_dt_stride": 1, "max_dt_stride": 4,
                "use_normalization": False,
                "well_dataset_info": {"unit": {"path": str(tmp_path / "data")}},
            },
        },
        "trainer": {
            "revin": {"_target_": "walrus.trainer.normalization_strat.SamplewiseRevNormalization",
                      "_partial_": True},
            "prediction_type": "delta",
            "epsilon": None,  # explicit null, as in walrus-tusk effective configs
            "validation_one_step_ensemble_size": None,
            "enable_amp": False,
            "amp_type": "bfloat16",
        },
        "model": {"_target_": "unused"},
    }
    config_path = tmp_path / "effective_config.yaml"
    OmegaConf.save(OmegaConf.create(cfg), config_path)
    checkpoint = tmp_path / "checkpoints" / "step_5"
    checkpoint.mkdir(parents=True)
    torch.save({"epoch": 5}, checkpoint / "metadata.pt")
    torch.save({"app": {"model": {}}}, checkpoint / "full_checkpoint.pt")
    return {"valid": valid, "train": train, "config": config_path, "checkpoint": checkpoint, "truth": truth, "root": tmp_path}


class ZeroDeltaModel(nn.Module):
    """Predicts no change; records field indices and RNG draws per call."""

    causal_in_time = False

    def __init__(self) -> None:
        super().__init__()
        self.field_indices: list[list[int]] = []
        self.draws: list[float] = []

    def forward(self, x, field_indices, bcs, metadata=None):
        self.field_indices.append([int(i) for i in field_indices])
        self.draws.append(float(torch.rand(())))  # stands in for patch jitter
        return torch.zeros_like(x[-1:])


@pytest.fixture()
def model(monkeypatch) -> ZeroDeltaModel:
    dummy = ZeroDeltaModel()
    monkeypatch.setattr(wr, "_load_model", lambda plan, device: dummy)
    return dummy


def _rollout(run, out: Path, **kwargs):
    return wr.run_well_rollout(
        checkpoint_path=run["checkpoint"], effective_config_path=run["config"],
        dataset_path=run["valid"], output_path=out, device="cpu", **kwargs,
    )


def test_full_length_persistence_rollout(run, model, tmp_path):
    out = tmp_path / "out"
    result = _rollout(run, out)
    for index, (name, damage) in enumerate(sorted(run["truth"].items())):
        ypred = np.load(out / f"ypred_step_5_sample_{index:04d}.npy")
        yref = np.load(out / f"yref_step_5_sample_{index:04d}.npy")
        n_out = damage.shape[1] - N_INPUT  # full trajectory by default
        assert ypred.shape == yref.shape == (1, n_out, GRID, GRID, 1)
        np.testing.assert_allclose(yref[0, ..., 0], damage[0, N_INPUT:], rtol=1e-6)
        last_input = damage[0, N_INPUT - 1]
        np.testing.assert_allclose(ypred[0, ..., 0], np.broadcast_to(last_input, ypred[0, ..., 0].shape), atol=1e-6)
    manifest = json.loads(Path(result["manifest_path"]).read_text())
    assert manifest["num_rollout_steps"] is None
    assert manifest["configured_constants_not_loaded"] == ["g_c"]
    assert manifest["epsilon"] == 1e-5 and manifest["ensemble_size"] == 1
    assert [s["rollout_steps"] for s in manifest["samples"]] == [9, 6]
    # damage and the loaded constant density reach the model; g_c's slot (2) does not.
    assert manifest["model_states"] == 3
    assert model.field_indices[0] == [0, 1]


def test_step_cap(run, model, tmp_path):
    _rollout(run, tmp_path / "out", num_rollout_steps=4)
    assert np.load(tmp_path / "out" / "ypred_step_5_sample_0000.npy").shape[1] == 4


def test_shards_partition_and_seeds_do_not_depend_on_order(run, model, tmp_path):
    _rollout(run, tmp_path / "all")
    draws_all = list(model.draws)
    model.draws.clear()
    _rollout(run, tmp_path / "s1", shard_index=1, num_shards=2)
    _rollout(run, tmp_path / "s0", shard_index=0, num_shards=2)
    assert sorted(p.name for p in (tmp_path / "s0").glob("ypred_*")) == ["ypred_step_5_sample_0000.npy"]
    assert sorted(p.name for p in (tmp_path / "s1").glob("ypred_*")) == ["ypred_step_5_sample_0001.npy"]
    # sample 1 ran first in the sharded order, yet sees the same random stream.
    n0 = 12 - N_INPUT
    assert model.draws[: 9 - N_INPUT] == draws_all[n0:]
    assert model.draws[9 - N_INPUT:] == draws_all[:n0]
    assert (tmp_path / "s0" / "rollout_manifest_shard000of002.json").is_file()


def test_skip_existing(run, model, tmp_path):
    _rollout(run, tmp_path / "out")
    calls = len(model.draws)
    result = _rollout(run, tmp_path / "out", skip_existing=True)
    assert len(model.draws) == calls
    manifest = json.loads(Path(result["manifest_path"]).read_text())
    assert {s["status"] for s in manifest["samples"]} == {"skipped_existing"}


def test_unlisted_file_constant_is_an_error(run, model):
    cfg = OmegaConf.load(run["config"])
    cfg.data.constant_field_names = []
    OmegaConf.save(cfg, run["config"])
    with pytest.raises(ValueError, match="does not list"):
        _rollout(run, run["root"] / "out", dry_run=True)


def test_trajectory_seed_depends_only_on_name():
    assert wr.trajectory_seed(0, "a.hdf5") == wr.trajectory_seed(0, "a.hdf5")
    assert wr.trajectory_seed(0, "a.hdf5") != wr.trajectory_seed(0, "b.hdf5")
    assert wr.trajectory_seed(1, "a.hdf5") != wr.trajectory_seed(0, "a.hdf5")


def test_dataset_matches_walrus_datamodule_rollout_validation(run, tmp_path):
    """Our per-file dataset equals Walrus' own rollout-validation dataset for that file."""
    from walrus.data.multidatamodule import MixedWellDataModule

    root = tmp_path / "dm"
    for split in ("train", "valid", "test"):
        (root / "data" / split).mkdir(parents=True)
    _write_well_file(root / "data" / "train" / "sample_0000000.hdf5", 12, seed=5)
    _write_well_file(root / "data" / "test" / "sample_0000000.hdf5", 10, seed=7)
    valid_file = root / "data" / "valid" / "sample_0000000.hdf5"
    _write_well_file(valid_file, 11, seed=6)

    cfg = OmegaConf.load(run["config"])
    override = dict(cfg.data.field_index_map_override)
    datamodule = MixedWellDataModule(
        well_base_path="",
        well_dataset_info={"unit": {"path": str(root)}},
        batch_size=1,
        n_steps_input=N_INPUT,
        n_steps_output=1,
        min_dt_stride=1,
        max_dt_stride=4,
        max_rollout_steps=wr._UNCAPPED_STEPS,
        field_index_map_override=dict(override),
        prefetch_field_names=False,
        data_workers=0,
    )
    expected = datamodule.rollout_val_datasets[0]
    ours = wr._build_dataset(cfg=cfg, dataset_id="unit", hdf5_path=valid_file, num_rollout_steps=None)

    assert ours.field_to_index_map == expected.field_to_index_map
    a, b = ours[[0]], expected[[0]]
    assert set(a) == set(b)
    for key in a:
        if isinstance(a[key], torch.Tensor):
            assert torch.equal(a[key], b[key]), key
    assert a["metadata"].field_names == b["metadata"].field_names


def test_precision_option(run, model, tmp_path):
    cfg = OmegaConf.load(run["config"])
    cfg.trainer.enable_amp = True
    OmegaConf.save(cfg, run["config"])
    as_config = json.loads(Path(_rollout(run, tmp_path / "a")["manifest_path"]).read_text())
    assert as_config["amp_enabled"] is True and as_config["amp_dtype"] == "bfloat16"
    fp32 = json.loads(Path(_rollout(run, tmp_path / "b", precision="fp32")["manifest_path"]).read_text())
    assert fp32["precision"] == "fp32" and fp32["amp_enabled"] is False and fp32["amp_dtype"] is None
    assert fp32["config_amp"] == {"enable_amp": True, "amp_type": "bfloat16"}
    with pytest.raises(ValueError, match="precision"):
        _rollout(run, tmp_path / "c", precision="fp64")


def test_constants_checked_against_training(run, model, tmp_path):
    with pytest.warns(RuntimeWarning, match="training data lacks them too"):
        result = _rollout(run, tmp_path / "out")
    manifest = json.loads(Path(result["manifest_path"]).read_text())
    assert manifest["training_constants"] == ["density"]
    assert manifest["training_constants_checked_against"].endswith("train/sample_0000000.hdf5")
    assert manifest["weights_loaded_strict"] is True
    assert manifest["checkpoint"]["kind"] == "full"


def test_constant_in_training_but_missing_from_rollout_file_is_an_error(run, model):
    _write_well_file(run["valid"] / "sample_0000001.hdf5", 9, seed=1, with_density=False)
    with pytest.raises(ValueError, match=r"lacks constant fields \['density'\]"):
        _rollout(run, run["root"] / "out")


def test_unreadable_training_data_warns(run, model, tmp_path):
    for path in run["train"].iterdir():
        path.unlink()
    run["train"].rmdir()
    with pytest.warns(RuntimeWarning, match="training data not readable"):
        result = _rollout(run, tmp_path / "out", dry_run=True)
    assert result["dry_run"]


def test_merged_checkpoint_file_is_accepted(run, model, tmp_path):
    merged = tmp_path / "weights" / "model_step_5.pt"
    merged.parent.mkdir()
    torch.save({"app": {"model": {}}}, merged)
    result = wr.run_well_rollout(
        checkpoint_path=merged, effective_config_path=run["config"], dataset_path=run["valid"],
        device="cpu",
    )
    assert Path(result["output_path"]) == tmp_path / "weights" / "model_step_5"
    assert (Path(result["output_path"]) / "ypred_model_step_5_sample_0000.npy").is_file()
    manifest = json.loads(Path(result["manifest_path"]).read_text())
    assert manifest["checkpoint"]["kind"] == "merged"


def test_model_input_record_names_slots_padding_and_constants():
    from types import SimpleNamespace

    batch = {
        "input_fields": torch.zeros(1, 8, 4, 4, 1, 4),
        "field_indices": torch.tensor([67, 80, 81, 83]),
        "padded_field_mask": torch.tensor([True, True, True, False]),
        "metadata": SimpleNamespace(constant_field_names={0: ["density"], 1: [], 2: []}, constant_scalar_names=[]),
    }
    record = wr.model_input_record(batch, {"damage": 67, "u_x": 80, "u_y": 81, "u_z": 83, "density": 28})
    assert record["input_channels"] == 4
    assert record["input_fields"] == ["damage", "u_x", "u_y", "u_z"]
    assert record["padded_input_fields"] == ["u_z"]
    assert record["constant_input_fields"] == ["density"]
    unmapped = wr.model_input_record({**batch, "metadata": None}, {"damage": 67})
    assert unmapped["input_fields"][1] == "<unmapped index 80>"
    assert unmapped["constant_input_fields"] == []


def test_first_step_mae_per_field_and_guarded_error():
    pred = torch.zeros(1, 3, 4, 4, 2)
    ref = torch.zeros(1, 3, 4, 4, 2)
    ref[:, 0, ..., 0] = 0.5   # first frame, damage
    ref[:, 1:, ..., 1] = 9.0  # later frames must not count
    assert wr.first_step_mae(pred, ref, ["damage", "H"]) == {"damage": 0.5, "H": 0.0}
    with pytest.raises(ValueError):
        wr.first_step_mae(pred, ref, ["damage"])
    with pytest.warns(RuntimeWarning):
        assert "error" in wr._first_step_mae_or_error(pred, ref, ["damage"])

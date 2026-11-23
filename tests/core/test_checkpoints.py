"""Strict checkpoint loading and merging (``walrus_tusk.core.checkpoints``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.distributed.checkpoint as dcp

from walrus_tusk.core import checkpoints as ck


class Tiny(nn.Module):
    def __init__(self, width: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Linear(2, width)
        self.decoder = nn.Linear(width, 2)
        self.register_buffer("scale", torch.ones(width))


def _seeded(width: int = 3, seed: int = 0) -> Tiny:
    torch.manual_seed(seed)
    return Tiny(width)


def _write_dcp(directory: Path, state: dict[str, torch.Tensor], epoch: int = 280) -> Path:
    directory.mkdir(parents=True)
    optimizer_state = {"step": torch.tensor(7.0)}
    dcp.save({"app": {"model": state, "optimizer": optimizer_state}}, checkpoint_id=str(directory))
    torch.save({"epoch": epoch, "val_loss": 0.5, "best_val_loss": 0.4}, directory / "metadata.pt")
    return directory


def _write_full(directory: Path, state: dict[str, torch.Tensor]) -> Path:
    directory.mkdir(parents=True)
    torch.save({"app": {"model": state}}, directory / "full_checkpoint.pt")
    torch.save({"epoch": 3}, directory / "metadata.pt")
    return directory


def _assert_same_weights(a: nn.Module, b: nn.Module) -> None:
    for (name, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), name


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_dcp_checkpoint_loads_strictly(tmp_path):
    source = _seeded(seed=1)
    path = _write_dcp(tmp_path / "step_280", dict(source.state_dict()))
    target = _seeded(seed=2)
    info = ck.load_model_weights(target, path)
    assert info["checkpoint_kind"] == "dcp"
    _assert_same_weights(source, target)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda s: s.pop("decoder.bias"), "missing 1"),
        (lambda s: s.__setitem__("extra.weight", torch.zeros(2)), "unexpected 1"),
        (lambda s: s.__setitem__("encoder.weight", torch.zeros(4, 2)), "shape mismatches 1"),
    ],
)
def test_dcp_mismatch_is_an_error(tmp_path, edit, message):
    state = dict(_seeded().state_dict())
    edit(state)
    path = _write_dcp(tmp_path / "step_1", state)
    with pytest.raises(RuntimeError, match=message):
        ck.load_model_weights(_seeded(), path)


def test_full_checkpoint_mismatch_is_an_error(tmp_path):
    state = dict(_seeded().state_dict())
    state.pop("scale")
    path = _write_full(tmp_path / "step_3", state)
    with pytest.raises(RuntimeError, match="missing 1"):
        ck.load_model_weights(_seeded(), path / "full_checkpoint.pt")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_merge_dcp_round_trip(tmp_path):
    source = _seeded(seed=1)
    path = _write_dcp(tmp_path / "run" / "checkpoints" / "step_280", dict(source.state_dict()))
    out = tmp_path / "merged" / "model_step_280.pt"
    info = ck.merge_checkpoint(path, out)

    assert info["source_kind"] == "dcp" and info["epoch"] == 280
    assert info["num_weights"] == len(source.state_dict())
    sidecar = json.loads(ck.merged_sidecar_path(out).read_text())
    assert sidecar["sha256"] == ck.sha256_file(out)
    payload = torch.load(out, weights_only=False)
    assert set(payload) == {"app", "metadata"} and set(payload["app"]) == {"model"}  # no optimizer

    assert ck.resolve_checkpoint(out) == (out.resolve(), "merged")
    target = _seeded(seed=2)
    assert ck.load_model_weights(target, out)["checkpoint_kind"] == "merged"
    _assert_same_weights(source, target)
    # A model of the wrong size cannot load it.
    with pytest.raises(RuntimeError, match="shape mismatches"):
        ck.load_model_weights(_seeded(width=4), out)

    fingerprint = ck.checkpoint_fingerprint(out)
    assert fingerprint["sha256"] == sidecar["sha256"] and fingerprint["merged_from"] == str(path.resolve())
    with pytest.raises(FileExistsError):
        ck.merge_checkpoint(path, out)
    with pytest.raises(ValueError, match="already a merged"):
        ck.merge_checkpoint(out, tmp_path / "again.pt")


def test_merge_full_checkpoint(tmp_path):
    source = _seeded(seed=3)
    path = _write_full(tmp_path / "step_3", dict(source.state_dict()))
    out = tmp_path / "m.pt"
    assert ck.merge_checkpoint(path, out)["source_kind"] == "full"
    target = _seeded(seed=4)
    ck.load_model_weights(target, out)
    _assert_same_weights(source, target)

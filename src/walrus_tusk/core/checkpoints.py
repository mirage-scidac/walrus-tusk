"""Walrus checkpoint locations, strict weight loading, and merging.

Walrus writes three kinds of checkpoint:

* ``dcp``: a directory with ``metadata.pt`` and torch.distributed.checkpoint (DCP) shards
  (``.metadata`` + ``__*.distcp``), written by FSDP/HSDP runs;
* ``full``: a directory with ``metadata.pt`` and ``full_checkpoint.pt`` (single-process runs);
* ``merged``: a single ``.pt`` file holding ``{"app": {"model": state_dict}}``, as written by
  ``merge_checkpoint`` (the same payload as ``full_checkpoint.pt``, without the directory).

``load_model_weights`` loads all three strictly: every model weight must be in the checkpoint,
the checkpoint may hold no model weight the model lacks, and shapes must agree. (Walrus'
``CheckPointLoader.load`` defaults to a partial DCP load, which leaves weights the checkpoint
does not provide at their initial values without an error.)
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import torch

CheckpointKind = Literal["dcp", "full", "merged"]
MODEL_PREFIX = "app.model."
MERGED_FORMAT = "walrus-tusk merged checkpoint v1"


def normalize_checkpoint_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.is_dir():
        return resolved
    if resolved.name == "full_checkpoint.pt":
        return resolved.parent
    raise ValueError(
        "checkpoint_path must be a Walrus checkpoint directory or full_checkpoint.pt"
    )


def validate_checkpoint_dir(path: Path) -> None:
    metadata = path / "metadata.pt"
    if not metadata.exists():
        raise FileNotFoundError(f"Checkpoint directory is missing metadata.pt: {path}")
    if not (path / "full_checkpoint.pt").exists() and not (path / ".metadata").exists():
        raise FileNotFoundError(
            "Checkpoint directory must contain full_checkpoint.pt or DCP .metadata: "
            f"{path}"
        )


def resolve_checkpoint(path: str | Path) -> tuple[Path, CheckpointKind]:
    """Checkpoint location and kind. ``full_checkpoint.pt`` resolves to its directory."""
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        if resolved.name == "full_checkpoint.pt":
            resolved = resolved.parent
        elif resolved.suffix == ".pt":
            return resolved, "merged"
        else:
            raise ValueError(f"Not a Walrus checkpoint file (expected .pt): {resolved}")
    if not resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")
    validate_checkpoint_dir(resolved)
    return resolved, "full" if (resolved / "full_checkpoint.pt").is_file() else "dcp"


def _model_payload(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    try:
        return payload["app"]["model"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} does not hold a Walrus model state ({{'app': {{'model': ...}}}})") from error


def dcp_model_shapes(checkpoint_dir: Path) -> dict[str, tuple[int, ...]]:
    """Model weight names and shapes recorded in a DCP checkpoint's ``.metadata``."""
    import torch.distributed.checkpoint as dcp

    metadata = dcp.FileSystemReader(str(checkpoint_dir)).read_metadata().state_dict_metadata
    return {
        key[len(MODEL_PREFIX):]: tuple(item.size)
        for key, item in metadata.items()
        if key.startswith(MODEL_PREFIX) and hasattr(item, "size")
    }


def check_weight_names(
    expected: dict[str, tuple[int, ...]], found: dict[str, tuple[int, ...]], *, source: Path
) -> None:
    """Raise unless ``found`` has exactly the weights in ``expected``, with the same shapes."""
    missing = sorted(set(expected) - set(found))
    unexpected = sorted(set(found) - set(expected))
    mismatched = sorted(
        f"{name}: model {expected[name]} vs checkpoint {found[name]}"
        for name in set(expected) & set(found)
        if tuple(expected[name]) != tuple(found[name])
    )
    if missing or unexpected or mismatched:
        def show(items: list[str]) -> str:
            return f"{len(items)} {items[:5]}{' ...' if len(items) > 5 else ''}"

        raise RuntimeError(
            f"Checkpoint {source} does not match the model: missing {show(missing)}; "
            f"unexpected {show(unexpected)}; shape mismatches {show(mismatched)}. "
            "Check that the config (fields, finetuning_mods) is the run's own."
        )


def load_model_weights(model: torch.nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    """Load a model's weights strictly from any Walrus checkpoint kind (see module docstring)."""
    path, kind = resolve_checkpoint(checkpoint_path)
    expected = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    if kind == "dcp":
        from walrus.trainer.checkpoints import CheckPointLoader

        check_weight_names(expected, dcp_model_shapes(path), source=path)
        CheckPointLoader(
            save_dir=path.parent, load_checkpoint_path=path, prioritize_resume=False
        ).load(model, optimizer=None, strict=True, local=False)
    else:
        file = path if kind == "merged" else path / "full_checkpoint.pt"
        state = _model_payload(file)
        check_weight_names(expected, {k: tuple(v.shape) for k, v in state.items()}, source=file)
        model.load_state_dict(state, strict=True)
    return {"checkpoint_path": str(path), "checkpoint_kind": kind, "num_weights": len(expected)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merged_sidecar_path(merged_path: Path) -> Path:
    return merged_path.with_name(merged_path.name + ".json")


def checkpoint_fingerprint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Cheap identity record for a manifest (no hashing of multi-GB weight files).

    Merged files: the sha256 recorded by ``merge_checkpoint`` (sidecar JSON), plus size/mtime.
    DCP directories: sha256 of the small ``.metadata`` index plus total shard bytes.
    ``full`` directories: size/mtime of ``full_checkpoint.pt``.
    """
    path, kind = resolve_checkpoint(checkpoint_path)
    record: dict[str, Any] = {"path": str(path), "kind": kind}
    if kind == "merged":
        stat = path.stat()
        record.update({"bytes": stat.st_size, "mtime": stat.st_mtime})
        sidecar = merged_sidecar_path(path)
        if sidecar.is_file():
            info = json.loads(sidecar.read_text(encoding="utf-8"))
            record["sha256"] = info.get("sha256")
            record["merged_from"] = info.get("source_checkpoint")
    elif kind == "dcp":
        record["dcp_metadata_sha256"] = sha256_file(path / ".metadata")
        record["shard_bytes"] = sum(p.stat().st_size for p in path.glob("__*.distcp"))
    else:
        stat = (path / "full_checkpoint.pt").stat()
        record.update({"bytes": stat.st_size, "mtime": stat.st_mtime})
    return record


def _empty_model_state_from_dcp(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    import torch.distributed.checkpoint as dcp

    metadata = dcp.FileSystemReader(str(checkpoint_dir)).read_metadata().state_dict_metadata
    state: dict[str, torch.Tensor] = {}
    for key, item in metadata.items():
        if key.startswith(MODEL_PREFIX) and hasattr(item, "size"):
            state[key[len(MODEL_PREFIX):]] = torch.empty(
                tuple(item.size), dtype=item.properties.dtype
            )
    if not state:
        raise ValueError(f"No model weights ({MODEL_PREFIX}*) in DCP checkpoint {checkpoint_dir}")
    return state


def merge_checkpoint(
    checkpoint_path: str | Path, output_path: str | Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Write a checkpoint's model weights to one ``.pt`` file (``{"app": {"model": ...}}``).

    No model is built: tensors are copied as stored (names, shapes and dtypes from the checkpoint
    itself), so no config or field map is needed and none can be got wrong. DCP shards are read
    with a strict planner (every listed weight must be readable). Optimizer state is dropped.
    Writes ``<output>.json`` next to the file with the source, epoch, weight count and sha256;
    load the result with ``load_model_weights`` (strict) to check it against a model.

    Adapted from Youssef Shoukry's ``coalesce_checkpoint.py`` (weight-delta analysis), which
    instead built the model from the config (sizing it from ``field_index_map_override``, which
    can be one slot short of Walrus' field map) and loaded the shards non-strictly.
    """
    source, kind = resolve_checkpoint(checkpoint_path)
    if kind == "merged":
        raise ValueError(f"{source} is already a merged checkpoint")
    output = Path(output_path).expanduser().resolve()
    if output.suffix != ".pt":
        raise ValueError(f"Merged checkpoint must be a .pt file: {output}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists (pass overwrite=True to replace it)")

    if kind == "dcp":
        import torch.distributed.checkpoint as dcp

        state = _empty_model_state_from_dcp(source)
        dcp.load(
            {"app": {"model": state}},
            checkpoint_id=str(source),
            planner=dcp.default_planner.DefaultLoadPlanner(allow_partial_load=False),
        )
    else:
        state = _model_payload(source / "full_checkpoint.pt")
    metadata_file = source / "metadata.pt"
    metadata = torch.load(metadata_file, weights_only=False) if metadata_file.is_file() else {}

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    torch.save({"app": {"model": state}, "metadata": metadata}, tmp)
    tmp.replace(output)

    # Read back and check names/shapes/dtypes against what was merged.
    reloaded = _model_payload(output)
    if set(reloaded) != set(state) or any(
        reloaded[k].shape != state[k].shape or reloaded[k].dtype != state[k].dtype for k in state
    ):
        raise RuntimeError(f"Merged file {output} does not read back as written")

    info = {
        "format": MERGED_FORMAT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_checkpoint": str(source),
        "source_kind": kind,
        "source_fingerprint": checkpoint_fingerprint(source),
        "epoch": metadata.get("epoch") if isinstance(metadata, dict) else None,
        "val_loss": metadata.get("val_loss") if isinstance(metadata, dict) else None,
        "num_weights": len(state),
        "num_parameters": int(sum(t.numel() for t in state.values())),
        "dtypes": sorted({str(t.dtype).replace("torch.", "") for t in state.values()}),
        "output": str(output),
        "bytes": output.stat().st_size,
        "sha256": sha256_file(output),
        "torch": torch.__version__,
    }
    merged_sidecar_path(output).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import resources, import_module
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FieldSchema:
    """Resolved field vocabulary for Walrus fine-tuning."""

    schema_version: int
    field_to_index_map: dict[str, int]
    variable_field_names: list[str]
    constant_field_names: list[str]
    path: Path | None = None


def _source_label(source: Any) -> str:
    return str(source)


def _source_suffix(source: Any) -> str:
    return Path(str(source)).suffix.lower()


def _source_exists(source: Any) -> bool:
    if hasattr(source, "is_file"):
        return bool(source.is_file())
    return Path(source).exists()


def _read_text(source: Any) -> str:
    if hasattr(source, "read_text"):
        return source.read_text(encoding="utf-8")
    return Path(source).read_text(encoding="utf-8")


def _load_mapping_file(source: Any) -> dict[str, Any]:
    if not _source_exists(source):
        raise FileNotFoundError(f"Schema source does not exist: {_source_label(source)}")
    if _source_suffix(source) == ".json":
        payload = json.loads(_read_text(source))
    else:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyYAML is required for YAML schema/config files.") from exc
        payload = yaml.safe_load(_read_text(source))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in schema source: {_source_label(source)}")
    return payload


def _normalize_name_list(values: list[str] | None, *, field_name: str) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{field_name} must be a list of strings")
    out: list[str] = []
    for name in values:
        norm = name.strip()
        if not norm:
            raise ValueError(f"{field_name} entries must be non-empty strings")
        if norm not in out:
            out.append(norm)
    return out


def _validate_field_to_index_map(field_to_index_map: dict[str, Any]) -> dict[str, int]:
    if not isinstance(field_to_index_map, dict) or not field_to_index_map:
        raise ValueError("field_to_index_map must be a non-empty mapping")
    out: dict[str, int] = {}
    used_indices: set[int] = set()
    for raw_name, raw_idx in field_to_index_map.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("field_to_index_map keys must be non-empty strings")
        if not isinstance(raw_idx, int) or raw_idx < 0:
            raise ValueError("field_to_index_map values must be non-negative integers")
        name = raw_name.strip()
        if raw_idx in used_indices:
            raise ValueError(f"Duplicate field index detected in schema: {raw_idx}")
        out[name] = raw_idx
        used_indices.add(raw_idx)
    return out


def load_walrus_field_index_map(path: str | Path | None = None) -> dict[str, int]:
    """Load the upstream Walrus field map without walrus-tusk extensions."""

    source_path = _walrus_field_map_source(path)
    return _validate_field_to_index_map(_load_mapping_file(source_path))


def _walrus_field_map_source(path: str | Path | None = None) -> Any:
    if path is not None:
        return Path(path).expanduser().resolve()

    try:
        walrus = import_module("walrus")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Cannot locate the installed walrus package; activate the walrus-tusk environment."
        ) from exc

    return resources.files(walrus).joinpath(
        "configs/data/field_index_map_override/full_well_field_index.yaml"
    )


def build_field_schema(
    *,
    walrus_field_map_path: str | Path | None = None,
    appended_fields: dict[str, int] | None = None,
    variable_field_names: list[str],
    constant_field_names: list[str],
    schema_version: int = 1,
) -> FieldSchema:
    """Build the walrus-tusk schema by appending fields to Walrus's field map."""

    source_path = _walrus_field_map_source(walrus_field_map_path)
    base_map = load_walrus_field_index_map(source_path)
    extensions = dict(appended_fields or {})
    field_to_index_map = dict(base_map)
    used = set(field_to_index_map.values())
    for name, idx in extensions.items():
        if name in field_to_index_map:
            raise ValueError(f"walrus-tusk field '{name}' already exists in Walrus field map")
        if idx in used:
            raise ValueError(f"walrus-tusk field '{name}' index {idx} collides with Walrus field map")
        field_to_index_map[name] = idx
        used.add(idx)

    schema = FieldSchema(
        schema_version=schema_version,
        field_to_index_map=field_to_index_map,
        variable_field_names=_normalize_name_list(
            variable_field_names,
            field_name="variable_field_names",
        ),
        constant_field_names=_normalize_name_list(
            constant_field_names,
            field_name="constant_field_names",
        ),
        path=source_path,
    )
    _validate_channel_subset(
        names=schema.variable_field_names,
        field_to_index_map=schema.field_to_index_map,
        field_name="variable_field_names",
    )
    _validate_channel_subset(
        names=schema.constant_field_names,
        field_to_index_map=schema.field_to_index_map,
        field_name="constant_field_names",
    )
    return schema


def _validate_channel_subset(
    *,
    names: list[str],
    field_to_index_map: dict[str, int],
    field_name: str,
) -> None:
    missing = [name for name in names if name not in field_to_index_map]
    if missing:
        raise ValueError(
            f"{field_name} entries are missing from field_to_index_map: {', '.join(missing)}"
        )


def load_field_schema(path: str | Path | None = None) -> FieldSchema:
    """Load an explicit schema file selected by the experiment config."""

    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValueError("schema_path must be specified explicitly")

    schema_path = Path(path).expanduser().resolve()
    payload = _load_mapping_file(schema_path)
    schema_version = payload.get("schema_version", 1)
    if not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError("schema_version must be a positive integer")

    variable_field_names = _normalize_name_list(
        payload.get("variable_field_names"),
        field_name="variable_field_names",
    )
    constant_field_names = _normalize_name_list(
        payload.get("constant_field_names"),
        field_name="constant_field_names",
    )
    if not variable_field_names:
        raise ValueError("schema file must define variable_field_names")
    if not constant_field_names:
        raise ValueError("schema file must define constant_field_names")

    if "field_to_index_map" in payload:
        field_to_index_map = _validate_field_to_index_map(payload["field_to_index_map"])
        schema = FieldSchema(
            schema_version=schema_version,
            field_to_index_map=field_to_index_map,
            variable_field_names=variable_field_names,
            constant_field_names=constant_field_names,
            path=schema_path,
        )
        _validate_channel_subset(
            names=schema.variable_field_names,
            field_to_index_map=schema.field_to_index_map,
            field_name="variable_field_names",
        )
        _validate_channel_subset(
            names=schema.constant_field_names,
            field_to_index_map=schema.field_to_index_map,
            field_name="constant_field_names",
        )
        return schema

    base_walrus_field_map_path = payload.get("base_walrus_field_map_path")
    if isinstance(base_walrus_field_map_path, str) and base_walrus_field_map_path.strip():
        base_walrus_field_map_path = Path(base_walrus_field_map_path)
        if not base_walrus_field_map_path.is_absolute():
            base_walrus_field_map_path = (schema_path.parent / base_walrus_field_map_path).resolve()
    else:
        base_walrus_field_map_path = None

    appended_fields = payload.get("appended_fields", {})
    if not isinstance(appended_fields, dict):
        raise ValueError("schema file appended_fields must be a mapping")
    schema = build_field_schema(
        walrus_field_map_path=base_walrus_field_map_path,
        appended_fields=appended_fields,
        variable_field_names=variable_field_names,
        constant_field_names=constant_field_names,
        schema_version=schema_version,
    )
    return replace(schema, path=schema_path)


def resolve_channel_metadata_from_schema(
    schema: FieldSchema,
    *,
    derived_variable_channels: list[str] | None = None,
    variable_field_names: list[str] | None = None,
    constant_field_names: list[str] | None = None,
) -> dict[str, Any]:
    # Accepted for config compatibility between prepare/render paths. Core does
    # not infer or validate derived channels; physics-specific converters own
    # that contract.
    _normalize_name_list(
        derived_variable_channels,
        field_name="derived_variable_channels",
    )

    resolved_variable_field_names = (
        list(schema.variable_field_names)
        if variable_field_names is None
        else _normalize_name_list(variable_field_names, field_name="variable_field_names")
    )
    if not resolved_variable_field_names:
        raise ValueError("variable_field_names must contain at least one channel")

    resolved_constant_field_names = (
        list(schema.constant_field_names)
        if constant_field_names is None
        else _normalize_name_list(constant_field_names, field_name="constant_field_names")
    )
    if not resolved_constant_field_names:
        raise ValueError("constant_field_names must contain at least one channel")
    overlap = set(resolved_variable_field_names) & set(resolved_constant_field_names)
    if overlap:
        raise ValueError(
            "Variable and constant channel names must be disjoint; overlap: "
            + ", ".join(sorted(overlap))
        )
    _validate_channel_subset(
        names=resolved_variable_field_names,
        field_to_index_map=schema.field_to_index_map,
        field_name="variable_field_names",
    )
    _validate_channel_subset(
        names=resolved_constant_field_names,
        field_to_index_map=schema.field_to_index_map,
        field_name="constant_field_names",
    )
    return {
        "schema_version": schema.schema_version,
        "schema_path": str(schema.path) if schema.path is not None else None,
        "field_to_index_map": dict(schema.field_to_index_map),
        "variable_field_names": resolved_variable_field_names,
        "constant_field_names": resolved_constant_field_names,
        "ordered_fields": resolved_variable_field_names + resolved_constant_field_names,
    }

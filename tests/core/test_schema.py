from pathlib import Path

import pytest
import importlib.resources as _importlib_resources

from walrus_tusk.core.schema import (
    build_field_schema,
    load_field_schema,
    load_walrus_field_index_map,
    resolve_channel_metadata_from_schema,
)


try:
    _walrus_pkg = __import__("walrus")
    WALRUS_FIELD_MAP = Path(
        str(
            _importlib_resources.files(_walrus_pkg).joinpath(
                "configs/data/field_index_map_override/full_well_field_index.yaml"
            )
        )
    )
except Exception:
    WALRUS_FIELD_MAP = Path(
        "walrus/walrus/configs/data/field_index_map_override/full_well_field_index.yaml"
    )


def test_schema_preserves_walrus_ids_and_appends_arbitrary_fields(tmp_path: Path):
    schema_path = tmp_path / "thermal_schema.yaml"
    schema_path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "appended_fields:",
                "  thermal_marker: 67",
                "  source_scalar: 68",
                "variable_field_names:",
                "  - thermal_marker",
                "constant_field_names:",
                "  - density",
                "  - source_scalar",
            ]
        ),
        encoding="utf-8",
    )
    schema = load_field_schema(schema_path)

    assert schema.schema_version == 1
    assert schema.field_to_index_map["density"] == 28
    assert schema.field_to_index_map["thermal_marker"] == 67
    assert schema.field_to_index_map["source_scalar"] == 68


def test_schema_allows_missing_constant_field_names(tmp_path: Path):
    schema_path = tmp_path / "no_constants_schema.yaml"
    schema_path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "field_to_index_map:",
                "  temperature: 1",
                "  density: 2",
                "variable_field_names:",
                "  - temperature",
            ]
        ),
        encoding="utf-8",
    )

    schema = load_field_schema(schema_path)
    metadata = resolve_channel_metadata_from_schema(schema)

    assert schema.constant_field_names == []
    assert metadata["constant_field_names"] == []
    assert metadata["ordered_fields"] == ["temperature"]


def test_load_walrus_field_index_map_excludes_walrus_tusk_fields():
    field_map = load_walrus_field_index_map()

    assert field_map["density"] == 28
    assert "damage" not in field_map


def test_resolve_channel_metadata_from_schema_uses_stable_ids():
    schema = build_field_schema(
        walrus_field_map_path=WALRUS_FIELD_MAP,
        appended_fields={"thermal_marker": 67, "source_scalar": 68},
        variable_field_names=["thermal_marker"],
        constant_field_names=["density", "source_scalar"],
    )

    metadata = resolve_channel_metadata_from_schema(
        schema,
        variable_field_names=["thermal_marker"],
        constant_field_names=["density", "source_scalar"],
    )

    assert metadata["ordered_fields"] == ["thermal_marker", "density", "source_scalar"]
    assert metadata["field_to_index_map"]["density"] == 28
    assert metadata["field_to_index_map"]["thermal_marker"] == 67


def test_build_field_schema_rejects_colliding_appended_field(tmp_path: Path):
    walrus_map = tmp_path / "field_map.yaml"
    walrus_map.write_text("density: 28\n", encoding="utf-8")

    with pytest.raises(ValueError, match="collides"):
        build_field_schema(
            walrus_field_map_path=walrus_map,
            appended_fields={"thermal_marker": 28},
            variable_field_names=["thermal_marker"],
            constant_field_names=["density"],
        )


def test_resolve_channel_metadata_from_schema_rejects_unknown_fields():
    schema = build_field_schema(
        walrus_field_map_path=WALRUS_FIELD_MAP,
        appended_fields={"thermal_marker": 67},
        variable_field_names=["thermal_marker"],
        constant_field_names=["density"],
    )

    with pytest.raises(ValueError, match="missing from field_to_index_map"):
        resolve_channel_metadata_from_schema(
            schema,
            variable_field_names=["thermal_marker", "unknown_field"],
            constant_field_names=["density"],
        )


def test_resolve_channel_metadata_allows_variable_fields_without_damage():
    schema = build_field_schema(
        walrus_field_map_path=WALRUS_FIELD_MAP,
        appended_fields={"thermal_marker": 67, "flux_marker": 68},
        variable_field_names=["thermal_marker", "flux_marker"],
        constant_field_names=["density"],
    )

    metadata = resolve_channel_metadata_from_schema(schema)

    assert metadata["variable_field_names"] == ["thermal_marker", "flux_marker"]
    assert "damage" not in metadata["variable_field_names"]


def test_load_field_schema_requires_explicit_path():
    with pytest.raises(ValueError, match="schema_path must be specified explicitly"):
        load_field_schema(None)

from walrus_tusk.phase_field.registry import default_phase_field_registry


def test_registry_contains_steel_horizontal_entry() -> None:
    registry = default_phase_field_registry()
    assert "phase_field_steel_horizontal_v1" in registry
    spec = registry["phase_field_steel_horizontal_v1"]
    assert spec.material == "steel"
    assert spec.loading == "horizontal_bc"
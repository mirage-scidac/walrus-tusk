from pathlib import Path


def test_core_does_not_import_phase_field() -> None:
    core_root = Path("src/walrus_tusk/core")
    offenders = []
    for path in core_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "walrus_tusk.phase_field" in text:
            offenders.append(str(path))

    assert offenders == []


def test_tests_do_not_use_full_walrus_base_config() -> None:
    tests_root = Path("tests")
    offenders = []
    dict_pattern = '"base_config": "' + "extended_config" + '"'
    yaml_pattern = "base_config: " + "extended_config"
    for path in tests_root.rglob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        if dict_pattern in text or yaml_pattern in text:
            offenders.append(str(path))

    assert offenders == []

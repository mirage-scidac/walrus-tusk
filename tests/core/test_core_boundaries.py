import re
from pathlib import Path


def test_core_does_not_import_phase_field() -> None:
    core_root = Path("src/walrus_tusk/core")
    offenders = []
    for path in core_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "walrus_tusk.phase_field" in text:
            offenders.append(str(path))

    assert offenders == []


# Phase-field fracture vocabulary must stay in domain packages (e.g. mirage-walrus-pff).
# Examples, notebooks, and test data may use it; package source may not.
DOMAIN_TOKEN_PATTERN = re.compile(
    r"crack|delta_d|\bdamage\b|\bg_c\b|\bgc_mean\b|psi_plus|\bpff\b|phase[_ -]?field",
    re.IGNORECASE,
)
# Deprecated CLI shim that maps the old crack-init flags onto generic events.
DOMAIN_TOKEN_ALLOWLIST = {"src/walrus_tusk/cli/_deprecated_event_flags.py"}


def test_package_source_has_no_phase_field_vocabulary() -> None:
    offenders = []
    for path in sorted(Path("src/walrus_tusk").rglob("*.py")):
        if path.as_posix() in DOMAIN_TOKEN_ALLOWLIST:
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if DOMAIN_TOKEN_PATTERN.search(line):
                offenders.append(f"{path}:{line_number}: {line.strip()}")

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

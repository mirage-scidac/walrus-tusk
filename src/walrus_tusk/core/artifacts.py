from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


MANIFEST_FILENAMES = (
    "walrus_tusk_manifest.yaml",
    "walrus_tusk_manifest.yml",
    "walrus_tusk_manifest.json",
)


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"walrus-tusk manifest not found: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyYAML is required for walrus-tusk manifests.") from exc
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in manifest: {path}")
    return data


def find_manifest(start_path: Path) -> Path | None:
    """Find a walrus-tusk manifest at or above an artifact path."""

    start = start_path.expanduser().resolve()
    roots = [start if start.is_dir() else start.parent]
    roots.extend(start.parents)
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for name in MANIFEST_FILENAMES:
            candidate = root / name
            if candidate.exists():
                return candidate
    return None


def relative_artifact_path(path: Path | None, *, manifest_path: Path) -> str | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    base = manifest_path.expanduser().resolve().parent
    try:
        return str(resolved.relative_to(base))
    except ValueError:
        return str(resolved)


def _path_values_from_manifest(
    manifest: dict[str, Any],
    *,
    path_keys: Iterable[str],
    legacy_keys: Iterable[str],
) -> list[str]:
    values: list[str] = []
    paths = manifest.get("paths")
    if isinstance(paths, dict):
        for key in path_keys:
            value = paths.get(key)
            if isinstance(value, str) and value:
                values.append(value)
    for key in legacy_keys:
        value = manifest.get(key)
        if isinstance(value, str) and value:
            values.append(value)
    return values


def _resolve_candidate(raw_path: str, *, manifest_path: Path) -> list[Path]:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        candidates = [path]
        for root in (manifest_path.parent, *manifest_path.parent.parents):
            relocated = root / path.name
            if relocated not in candidates:
                candidates.append(relocated)
        return candidates
    return [manifest_path.parent / path]


def resolve_manifest_artifact_path(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    path_keys: Iterable[str],
    legacy_keys: Iterable[str],
    default_filenames: Iterable[str] = (),
    must_exist: bool = True,
) -> Path:
    """Resolve an artifact path from a manifest, preferring manifest-local paths.

    Newer manifests store paths relative to the manifest file under ``paths``.
    Older manifests stored absolute paths at the top level. If an older absolute
    path no longer exists, try a relocated file with the same basename beside the
    current manifest before failing.
    """

    manifest_file = manifest_path.expanduser().resolve()
    checked: list[Path] = []
    for raw_path in _path_values_from_manifest(
        manifest,
        path_keys=path_keys,
        legacy_keys=legacy_keys,
    ):
        for candidate in _resolve_candidate(raw_path, manifest_path=manifest_file):
            resolved = candidate.expanduser().resolve()
            checked.append(resolved)
            if not must_exist or resolved.exists():
                return resolved

    for filename in default_filenames:
        candidate = (manifest_file.parent / filename).resolve()
        checked.append(candidate)
        if not must_exist or candidate.exists():
            return candidate

    names = ", ".join([*path_keys, *legacy_keys])
    if not checked:
        raise ValueError(f"Manifest does not include an artifact path for: {names}")
    checked_text = ", ".join(str(path) for path in checked)
    raise FileNotFoundError(f"Manifest artifact path not found for {names}; checked: {checked_text}")

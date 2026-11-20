"""Deprecated phase-field crack-initiation CLI flags.

Before latent events were generalized, the latent plotting commands hardcoded a
phase-field fracture "crack init" event: the first ``delta_d_max`` above a cutoff
(0.02 by default). These shims keep existing scripts working while printing a
deprecation warning. They are hidden from ``--help`` and are the only place in
walrus-tusk that knows about this event; new code should pass ``--event-spec``.

Remove this module (and its use in ``_latent_event_args``) after one release.
The boundary test in tests/core/test_core_boundaries.py allowlists only this file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable
import warnings

import numpy as np

from walrus_tusk.core.latent_events import EventSpec


LEGACY_EVENT_COLUMN = "delta_d_max"
LEGACY_DEFAULT_CUTOFF = 0.02
_REPLACEMENT_HINT = (
    "use --event-spec <file.yaml> with column: delta_d_max, threshold: <cutoff>, "
    "label: crack init, slug: crack_init"
)


def add_deprecated_event_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_deprecated_align: bool = False,
) -> None:
    parser.add_argument(
        "--crack-init-delta-cutoff",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    if include_deprecated_align:
        parser.add_argument(
            "--align-to-crack-init",
            action="store_true",
            help=argparse.SUPPRESS,
        )


def legacy_crack_init_event(cutoff: float = LEGACY_DEFAULT_CUTOFF, *, op: str = ">") -> EventSpec:
    return EventSpec(
        column=LEGACY_EVENT_COLUMN,
        threshold=cutoff,
        op=op,
        label="crack init",
        slug="crack_init",
    )


def deprecated_flags_used(args: argparse.Namespace) -> bool:
    return (
        getattr(args, "crack_init_delta_cutoff", None) is not None
        or bool(getattr(args, "align_to_crack_init", False))
    )


def _files_have_legacy_column(embedding_files: Iterable[str | Path]) -> bool:
    files = list(embedding_files)
    if not files:
        return False
    for path in files:
        with np.load(Path(path).expanduser(), allow_pickle=False) as payload:
            if LEGACY_EVENT_COLUMN not in payload.files:
                return False
    return True


def _warn(message: str) -> None:
    warnings.warn(message, FutureWarning, stacklevel=3)


def resolve_deprecated_event(
    args: argparse.Namespace,
    *,
    embedding_files: Iterable[str | Path],
    implicit: bool,
    op: str = ">",
    requires_align: bool = False,
) -> EventSpec | None:
    """Translate deprecated flags (or the old implicit default) to an EventSpec.

    implicit: when no event flags are given at all, reproduce the old behavior of
        using crack init automatically if every file has ``delta_d_max``.
    op: comparison the old command used (velocity used ``>=``; others ``>``).
    requires_align: the old command only used the event with --align-to-crack-init
        (velocity); a cutoff alone had no effect there.
    """

    cutoff = getattr(args, "crack_init_delta_cutoff", None)
    align = bool(getattr(args, "align_to_crack_init", False))
    if requires_align and not align:
        if cutoff is not None:
            _warn("--crack-init-delta-cutoff is deprecated and has no effect without alignment.")
        return None
    if cutoff is not None or align:
        used = "--crack-init-delta-cutoff" if cutoff is not None else "--align-to-crack-init"
        _warn(f"{used} is deprecated; {_REPLACEMENT_HINT}.")
        return legacy_crack_init_event(
            LEGACY_DEFAULT_CUTOFF if cutoff is None else cutoff,
            op=op,
        )
    if implicit and _files_have_legacy_column(embedding_files):
        _warn(
            "No --event-spec given; falling back to the deprecated implicit crack-init "
            f"event ({LEGACY_EVENT_COLUMN}{op}{LEGACY_DEFAULT_CUTOFF:g}). This fallback "
            f"will be removed; {_REPLACEMENT_HINT}."
        )
        return legacy_crack_init_event(op=op)
    return None

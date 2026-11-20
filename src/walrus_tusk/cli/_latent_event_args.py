"""Shared CLI argument for latent-event definitions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from walrus_tusk.cli._deprecated_event_flags import (
    add_deprecated_event_arguments,
    deprecated_flags_used,
    resolve_deprecated_event,
)
from walrus_tusk.core.latent_events import EventSpec, load_event_spec


def add_event_arguments(parser: argparse.ArgumentParser, *, include_deprecated_align: bool = False) -> None:
    parser.add_argument(
        "--event-spec",
        default=None,
        metavar="FILE",
        help=(
            "Optional YAML event definition (keys: column, threshold, and optional "
            "op, label, slug, pre_label, post_label, embedding_kind). The event is "
            "the first timestep per trajectory where column op threshold; plots mark "
            "and align to it."
        ),
    )
    add_deprecated_event_arguments(parser, include_deprecated_align=include_deprecated_align)


def event_from_args(
    args: argparse.Namespace,
    *,
    embedding_files: Iterable[str | Path],
    implicit_legacy: bool,
    legacy_op: str = ">",
    legacy_requires_align: bool = False,
) -> EventSpec | None:
    """Resolve the event from --event-spec, or from deprecated event flags."""

    spec_path = getattr(args, "event_spec", None)
    if spec_path is not None:
        if deprecated_flags_used(args):
            raise ValueError("Do not combine --event-spec with deprecated event flags.")
        return load_event_spec(Path(spec_path))
    return resolve_deprecated_event(
        args,
        embedding_files=embedding_files,
        implicit=implicit_legacy,
        op=legacy_op,
        requires_align=legacy_requires_align,
    )

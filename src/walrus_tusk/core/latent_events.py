"""Domain-agnostic trajectory events for latent-space analysis.

An event marks the first timestep in each trajectory where a per-timestep column
crosses a threshold (for example, the onset of a physical transition). Latent
plots use it to split points into pre/post stages, to align trajectories, and to
mark the transition on highlighted curves.

Domain packages supply the event definition (column, threshold, labels), either as
an :class:`EventSpec` in Python or as a small YAML file loaded with
:func:`load_event_spec`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np


EVENT_OPS = (">", ">=")
EVENT_STAGE_PRE = "pre"
EVENT_STAGE_POST = "post"
_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


@dataclass(frozen=True)
class EventSpec:
    """Threshold-crossing event used to align and annotate latent trajectories.

    column: per-timestep numeric column in the latent .npz file.
    threshold / op: the event is the first timestep with ``column op threshold``.
    label: human-readable name used in legends and axis labels.
    slug: filesystem-safe name used in output filenames.
    pre_label / post_label: legend text for points before/after the event.
        Default to ``pre-<slug>`` / ``post-<slug>`` with underscores as hyphens.
    embedding_kind: rows used to locate the event in each trajectory. Falls back
        to all rows of the trajectory when no row of this kind is present.
    """

    column: str
    threshold: float
    op: str = ">"
    label: str = "event"
    slug: str = "event"
    pre_label: str | None = None
    post_label: str | None = None
    embedding_kind: str = "autoregressive"

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("EventSpec.column must be a non-empty column name.")
        if self.op not in EVENT_OPS:
            raise ValueError(f"EventSpec.op must be one of {EVENT_OPS}, got {self.op!r}.")
        if not _SLUG_PATTERN.match(self.slug):
            raise ValueError(
                f"EventSpec.slug must be filename-safe (letters, digits, _ . + -), got {self.slug!r}."
            )
        object.__setattr__(self, "threshold", float(self.threshold))

    @property
    def resolved_pre_label(self) -> str:
        return self.pre_label or f"pre-{self.slug.replace('_', '-')}"

    @property
    def resolved_post_label(self) -> str:
        return self.post_label or f"post-{self.slug.replace('_', '-')}"

    def stage_label(self, stage: str) -> str:
        return self.resolved_post_label if stage == EVENT_STAGE_POST else self.resolved_pre_label

    def describe(self) -> str:
        return f"{self.column}{self.op}{self.threshold:g}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def crosses(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if self.op == ">=":
            return np.isfinite(values) & (values >= self.threshold)
        return np.isfinite(values) & (values > self.threshold)


def event_spec_from_mapping(payload: Mapping[str, Any]) -> EventSpec:
    allowed = {field.name for field in fields(EventSpec)}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown event spec keys {unknown}; allowed keys: {sorted(allowed)}")
    missing = [name for name in ("column", "threshold") if name not in payload]
    if missing:
        raise ValueError(f"Event spec is missing required keys: {missing}")
    return EventSpec(**dict(payload))


def load_event_spec(path: str | Path) -> EventSpec:
    """Load an EventSpec from a YAML (or JSON) mapping."""

    import yaml  # type: ignore

    resolved = Path(path).expanduser().resolve()
    with resolved.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Event spec {resolved} must contain a mapping.")
    return event_spec_from_mapping(payload)


def require_event_column(table: Any, event: EventSpec) -> None:
    if event.column not in table.columns:
        raise KeyError(
            f"{table.path} is missing event column {event.column!r} "
            f"(event {event.label!r}). Available columns: {sorted(table.columns)}"
        )


def tables_have_event_column(tables: list[Any], event: EventSpec | None) -> bool:
    return event is not None and all(event.column in table.columns for table in tables)


def _event_search_indices(
    table: Any,
    trajectory_id: str,
    embedding_kind: str,
) -> np.ndarray:
    trajectory_mask = table.trajectory_id == trajectory_id
    if embedding_kind == "all":
        mask = trajectory_mask
    else:
        mask = trajectory_mask & (table.embedding_kind == embedding_kind)
        if not np.any(mask):
            mask = trajectory_mask
    indices = np.flatnonzero(mask)
    order = np.argsort(table.timestep[indices], kind="stable")
    return indices[order]


def event_timestep(
    table: Any,
    trajectory_id: str,
    event: EventSpec,
    *,
    embedding_kind: str | None = None,
) -> float | None:
    """Timestep of the first event crossing in one trajectory, or None."""

    require_event_column(table, event)
    indices = _event_search_indices(
        table,
        trajectory_id,
        embedding_kind or event.embedding_kind,
    )
    values = np.asarray(table.columns[event.column], dtype=np.float32)[indices]
    crossing = np.flatnonzero(event.crosses(values))
    if not crossing.size:
        return None
    return float(table.timestep[indices[crossing[0]]])


def event_stage_labels(table: Any, event: EventSpec | None) -> np.ndarray:
    """Per-row EVENT_STAGE_PRE / EVENT_STAGE_POST labels.

    A row is post-event when its timestep is at or after its trajectory's event
    timestep. All rows are pre-event when ``event`` is None, the column is
    missing, or the trajectory never crosses.
    """

    row_count = table.embedding.shape[0]
    labels = np.full(row_count, EVENT_STAGE_PRE, dtype="<U4")
    if event is None or event.column not in table.columns:
        return labels
    for trajectory_id in sorted(set(str(value) for value in table.trajectory_id)):
        crossing_timestep = event_timestep(table, trajectory_id, event)
        if crossing_timestep is None:
            continue
        trajectory_mask = table.trajectory_id == trajectory_id
        labels[trajectory_mask & (table.timestep >= crossing_timestep)] = EVENT_STAGE_POST
    return labels

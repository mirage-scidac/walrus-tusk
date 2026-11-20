from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.core.latent_events import (
    EVENT_STAGE_POST,
    EVENT_STAGE_PRE,
    EventSpec,
    event_stage_labels,
    event_timestep,
    load_event_spec,
)
from walrus_tusk.core.latent_projection import load_latent_embedding


def _write(path: Path) -> None:
    # Trajectory a crosses at t=1 (autoregressive) / t=2 (teacher-forced);
    # trajectory b reaches exactly the threshold at t=2 and never exceeds it.
    np.savez_compressed(
        path,
        embedding=np.zeros((8, 2), dtype=np.float32),
        trajectory_id=np.asarray(["a"] * 6 + ["b"] * 2),
        timestep=np.asarray([0, 1, 2, 0, 1, 2, 1, 2], dtype=np.int64),
        embedding_kind=np.asarray(
            ["autoregressive"] * 3 + ["teacher_forced"] * 3 + ["autoregressive"] * 2
        ),
        signal=np.asarray([0.0, 0.5, np.nan, 0.0, 0.0, 0.5, 0.0, 0.2], dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": "events"})),
    )


def test_event_timestep_uses_configured_rows_and_op(tmp_path: Path) -> None:
    path = tmp_path / "events.npz"
    _write(path)
    table = load_latent_embedding(path)

    strict = EventSpec(column="signal", threshold=0.2)
    inclusive = EventSpec(column="signal", threshold=0.2, op=">=")
    teacher = EventSpec(column="signal", threshold=0.2, embedding_kind="teacher_forced")

    assert event_timestep(table, "a", strict) == 1.0
    assert event_timestep(table, "a", teacher) == 2.0
    assert event_timestep(table, "b", strict) is None
    assert event_timestep(table, "b", inclusive) == 2.0


def test_event_stage_labels_mark_rows_at_or_after_event(tmp_path: Path) -> None:
    path = tmp_path / "events.npz"
    _write(path)
    table = load_latent_embedding(path)

    labels = event_stage_labels(table, EventSpec(column="signal", threshold=0.2))

    assert labels.tolist() == [
        EVENT_STAGE_PRE,
        EVENT_STAGE_POST,
        EVENT_STAGE_POST,
        EVENT_STAGE_PRE,
        EVENT_STAGE_POST,
        EVENT_STAGE_POST,
        EVENT_STAGE_PRE,
        EVENT_STAGE_PRE,
    ]
    assert set(event_stage_labels(table, None).tolist()) == {EVENT_STAGE_PRE}


def test_event_timestep_reports_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "events.npz"
    _write(path)
    table = load_latent_embedding(path)

    with pytest.raises(KeyError, match="missing_column"):
        event_timestep(table, "a", EventSpec(column="missing_column", threshold=0.0))


def test_event_spec_labels_and_validation() -> None:
    spec = EventSpec(column="c", threshold=1, label="phase change", slug="phase_change")
    assert spec.resolved_pre_label == "pre-phase-change"
    assert spec.resolved_post_label == "post-phase-change"
    assert spec.describe() == "c>1"
    with pytest.raises(ValueError, match="op"):
        EventSpec(column="c", threshold=1, op="<")
    with pytest.raises(ValueError, match="slug"):
        EventSpec(column="c", threshold=1, slug="has space")


def test_load_event_spec_yaml(tmp_path: Path) -> None:
    spec_path = tmp_path / "event.yaml"
    spec_path.write_text(
        "column: c\nthreshold: 0.5\nop: '>='\nlabel: onset\nslug: onset\n",
        encoding="utf-8",
    )
    assert load_event_spec(spec_path) == EventSpec(
        column="c", threshold=0.5, op=">=", label="onset", slug="onset"
    )

    spec_path.write_text("column: c\nthreshold: 0.5\nunknown: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_event_spec(spec_path)

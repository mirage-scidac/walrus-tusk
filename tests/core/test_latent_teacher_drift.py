from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.cli.plot_latent_teacher_drift import (
    _parse_labels,
    build_parser,
    run_from_args,
)
from walrus_tusk.core import latent_teacher_drift
from walrus_tusk.core.latent_events import EventSpec
from walrus_tusk.core.latent_teacher_drift import plot_latent_teacher_drift


CRACK_EVENT = EventSpec(
    column="delta_d_max",
    threshold=0.02,
    label="crack init",
    slug="crack_init",
)


def _write_teacher_drift_embeddings(
    path: Path,
    *,
    config_id: str,
    scale: float = 1.0,
) -> None:
    trajectory_id = []
    timestep = []
    embedding_kind = []
    embedding = []
    latent_l2_to_teacher = []
    delta_d_max = []
    for trajectory in ("a", "b"):
        for kind in ("autoregressive", "teacher_forced"):
            for step in (0, 1, 2):
                trajectory_id.append(trajectory)
                timestep.append(step)
                embedding_kind.append(kind)
                teacher = np.asarray([float(step), 0.0], dtype=np.float32) * scale
                if kind == "teacher_forced":
                    vector = teacher
                    drift = 0.0
                else:
                    drift = scale * (0.1 + 0.1 * step)
                    vector = teacher + np.asarray([drift, 0.0], dtype=np.float32)
                embedding.append(vector)
                latent_l2_to_teacher.append(drift)
                delta_d_max.append(0.03 if step == 1 else 0.0)
    np.savez_compressed(
        path,
        embedding=np.asarray(embedding, dtype=np.float32),
        trajectory_id=np.asarray(trajectory_id),
        timestep=np.asarray(timestep, dtype=np.int64),
        embedding_kind=np.asarray(embedding_kind),
        latent_l2_to_teacher=np.asarray(latent_l2_to_teacher, dtype=np.float32),
        delta_d_max=np.asarray(delta_d_max, dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": config_id})),
    )


def test_plot_latent_teacher_drift_rejects_duplicate_config_ids(tmp_path: Path) -> None:
    # Same config_id would merge both models into one curve and one legend entry.
    first = tmp_path / "M_d.npz"
    second = tmp_path / "M_du.npz"
    _write_teacher_drift_embeddings(first, config_id="step_270")
    _write_teacher_drift_embeddings(second, config_id="step_270", scale=2.0)

    with pytest.raises(ValueError, match="distinct config_ids"):
        plot_latent_teacher_drift(
            embedding_files=[first, second], output_dir=tmp_path / "plots", event=CRACK_EVENT,
        )


def test_plot_latent_teacher_drift_renders_outputs(tmp_path: Path) -> None:
    first = tmp_path / "M_d.npz"
    second = tmp_path / "M_du.npz"
    _write_teacher_drift_embeddings(first, config_id="M_d")
    _write_teacher_drift_embeddings(second, config_id="M_du", scale=2.0)

    result = plot_latent_teacher_drift(
        embedding_files=[first, second],
        output_dir=tmp_path / "plots",
        event=CRACK_EVENT,
        normalization="teacher-step",
        window_start=0,
        window_end=1,
        include_raw_diagnostic=True,
    )

    assert result["config_ids"] == ["M_d", "M_du"]
    assert result["normalization"] == "teacher-step"
    assert result["num_trajectory_series"] == 4
    output_names = {Path(path).name for path in result["output_paths"]}
    assert result["time_axis"] == "fraction"
    assert output_names == {
        "latent_teacher_drift_since_crack_init_fraction.pdf",
        "latent_teacher_drift_spaghetti_fraction.pdf",
        "latent_teacher_drift_window_summary_fraction.pdf",
        "latent_teacher_drift_since_crack_init_fraction_raw.pdf",
    }
    for path in result["output_paths"]:
        rendered = Path(path)
        assert rendered.exists()
        assert rendered.read_bytes().startswith(b"%PDF")


def test_plot_latent_teacher_drift_caps_series_after_crack_init(
    tmp_path: Path,
    monkeypatch,
) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    aggregate_calls: list[dict[str, object]] = []
    spaghetti_calls: list[dict[str, object]] = []

    def fake_plot_aggregate(**kwargs):
        aggregate_calls.append(kwargs)
        return kwargs["output_path"]

    def fake_plot_spaghetti(**kwargs):
        spaghetti_calls.append(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(latent_teacher_drift, "_plot_aggregate", fake_plot_aggregate)
    monkeypatch.setattr(latent_teacher_drift, "_plot_spaghetti", fake_plot_spaghetti)
    monkeypatch.setattr(
        latent_teacher_drift,
        "_plot_window_summary",
        lambda **kwargs: kwargs["output_path"],
    )

    result = plot_latent_teacher_drift(
        event=CRACK_EVENT,
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        normalization="raw",
        time_axis="timesteps",
        max_trajectory_length=1,
        window_start=0,
        window_end=1,
    )

    assert result["max_trajectory_length"] == 1
    assert result["num_trajectory_series"] == 2
    series = aggregate_calls[0]["series"]
    assert [item.relative_time.tolist() for item in series] == [
        [0.0, 1.0],
        [0.0, 1.0],
    ]
    assert [item.drift.shape[0] for item in series] == [2, 2]
    assert spaghetti_calls[0]["normalization"] == "raw"


def test_plot_latent_teacher_drift_uses_custom_legend_labels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    first = tmp_path / "M_d.npz"
    second = tmp_path / "M_du.npz"
    _write_teacher_drift_embeddings(first, config_id="M_d")
    _write_teacher_drift_embeddings(second, config_id="M_du", scale=2.0)
    args = build_parser().parse_args(
        [
            str(first),
            str(second),
            "--output-dir",
            str(tmp_path / "plots"),
            "--label",
            r"M_d=$M_\phi$",
            "--label",
            r"M_du=$M_{\phi \boldsymbol{u}}$",
        ]
    )
    legend_labels: list[list[str]] = []
    import matplotlib.axes

    original_legend = matplotlib.axes.Axes.legend

    def recording_legend(self, *legend_args, **legend_kwargs):
        legend_labels.append(self.get_legend_handles_labels()[1])
        return original_legend(self, *legend_args, **legend_kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "legend", recording_legend)

    plot_latent_teacher_drift(
        embedding_files=[first, second],
        output_dir=tmp_path / "plots",
        event=CRACK_EVENT,
        window_start=0,
        window_end=1,
        labels=_parse_labels(args.labels),
    )

    assert legend_labels[0] == [r"$M_\phi$", r"$M_{\phi \boldsymbol{u}}$"]
    with pytest.raises(ValueError, match="unknown config_ids"):
        plot_latent_teacher_drift(
            event=CRACK_EVENT,
            embedding_files=[first],
            output_dir=tmp_path / "plots",
            labels={"missing": "x"},
        )


def test_plot_latent_teacher_drift_cli_runner(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")

    parser = build_parser()
    args = parser.parse_args(
        [
            str(embeddings),
            "--output-dir",
            str(tmp_path / "plots"),
            "--crack-init-delta-cutoff",
            "0.02",
            "--normalization",
            "raw",
            "--spread",
            "minmax",
            "--window-start",
            "0",
            "--window-end",
            "1",
            "--no-raw-diagnostic",
            "--max-trajectory-length",
            "100",
            "--time-axis",
            "timesteps",
        ]
    )

    with pytest.warns(FutureWarning, match="crack-init-delta-cutoff is deprecated"):
        result = run_from_args(args)

    assert result["event"]["column"] == "delta_d_max"
    assert result["event"]["threshold"] == 0.02
    assert result["normalization"] == "raw"
    assert result["spread"] == "minmax"
    assert result["max_trajectory_length"] == 100
    assert len(result["raw_diagnostic_paths"]) == 0


def _write_variable_length_embeddings(path: Path) -> None:
    """Trajectory a: init at 2, failure at 4. Trajectory b: init at 1, failure at 9."""
    rows = {"a": (2, 4), "b": (1, 9)}
    trajectory_id = []
    timestep = []
    embedding_kind = []
    embedding = []
    latent_l2_to_teacher = []
    delta_d_max = []
    for trajectory, (init_step, final_step) in rows.items():
        for kind in ("autoregressive", "teacher_forced"):
            for step in range(final_step + 1):
                trajectory_id.append(trajectory)
                timestep.append(step)
                embedding_kind.append(kind)
                embedding.append([float(step), 0.0])
                latent_l2_to_teacher.append(
                    0.0 if kind == "teacher_forced" else float(step)
                )
                delta_d_max.append(0.05 if step == init_step else 0.0)
    np.savez_compressed(
        path,
        embedding=np.asarray(embedding, dtype=np.float32),
        trajectory_id=np.asarray(trajectory_id),
        timestep=np.asarray(timestep, dtype=np.int64),
        embedding_kind=np.asarray(embedding_kind),
        latent_l2_to_teacher=np.asarray(latent_l2_to_teacher, dtype=np.float32),
        delta_d_max=np.asarray(delta_d_max, dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": "M_d"})),
    )


def test_fraction_time_axis_rescales_crack_init_to_failure(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_variable_length_embeddings(embeddings)
    table = latent_teacher_drift.load_latent_embedding(embeddings)

    series, skipped, _ = latent_teacher_drift._trajectory_series(
        table,
        event=CRACK_EVENT,
        normalization="raw",
        time_axis="fraction",
    )

    assert skipped == []
    by_id = {item.trajectory_id: item for item in series}
    np.testing.assert_allclose(by_id["a"].relative_time, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(by_id["a"].drift, [2.0, 3.0, 4.0])
    np.testing.assert_allclose(by_id["b"].relative_time, np.arange(9) / 8.0)
    np.testing.assert_allclose(by_id["b"].drift, np.arange(1, 10))

    aggregates = latent_teacher_drift._aggregate_series(series, time_axis="fraction")
    time, mean, _std, minimum, maximum = aggregates["M_d"]
    np.testing.assert_allclose(time, latent_teacher_drift.FRACTION_GRID)
    # At fraction 0.5: a interpolates to 3.0, b to 5.0.
    middle = int(np.argmin(np.abs(time - 0.5)))
    assert mean[middle] == pytest.approx(4.0)
    assert minimum[middle] == pytest.approx(3.0)
    assert maximum[middle] == pytest.approx(5.0)


def test_fraction_time_axis_skips_trajectory_failing_at_crack_init(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    table = latent_teacher_drift.load_latent_embedding(embeddings)
    delta = table.columns["delta_d_max"]
    delta[:] = np.where(table.timestep == 2, 0.05, 0.0)

    series, skipped, _ = latent_teacher_drift._trajectory_series(
        table,
        event=CRACK_EVENT,
        normalization="raw",
        time_axis="fraction",
    )

    assert series == []
    assert skipped == ["a", "b"]


def test_fraction_time_axis_rejects_max_trajectory_length(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")

    with pytest.raises(ValueError, match="max_trajectory_length"):
        plot_latent_teacher_drift(
            event=CRACK_EVENT,
            embedding_files=[embeddings],
            output_dir=tmp_path / "plots",
            max_trajectory_length=10,
        )


def test_plot_latent_teacher_drift_cli_event_spec_matches_deprecated_flag(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    common = [str(embeddings), "--normalization", "raw", "--no-raw-diagnostic"]

    new_result = run_from_args(
        build_parser().parse_args(
            common
            + [
                "--output-dir",
                str(tmp_path / "new"),
                "--event-spec",
                str(_write_event_spec(tmp_path / "crack_init.yaml")),
            ]
        )
    )
    with pytest.warns(FutureWarning):
        old_result = run_from_args(
            build_parser().parse_args(
                common
                + ["--output-dir", str(tmp_path / "old"), "--crack-init-delta-cutoff", "0.02"]
            )
        )

    assert new_result["event"] == old_result["event"]
    assert sorted(Path(path).name for path in new_result["output_paths"]) == sorted(
        Path(path).name for path in old_result["output_paths"]
    )


def test_plot_latent_teacher_drift_cli_rejects_mixed_event_flags(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    args = build_parser().parse_args(
        [
            str(embeddings),
            "--output-dir",
            str(tmp_path / "plots"),
            "--event-spec",
            str(_write_event_spec(tmp_path / "crack_init.yaml")),
            "--crack-init-delta-cutoff",
            "0.02",
        ]
    )

    with pytest.raises(ValueError, match="deprecated event flags"):
        run_from_args(args)


def test_plot_latent_teacher_drift_cli_implicit_legacy_event_warns(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    args = build_parser().parse_args(
        [str(embeddings), "--output-dir", str(tmp_path / "plots"), "--no-raw-diagnostic"]
    )

    with pytest.warns(FutureWarning, match="implicit crack-init event"):
        result = run_from_args(args)

    assert result["event"]["slug"] == "crack_init"


def test_plot_latent_teacher_drift_without_event_uses_trajectory_time(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    with np.load(embeddings) as payload:
        data = {name: payload[name] for name in payload.files if name != "delta_d_max"}
    np.savez_compressed(embeddings, **data)

    result = run_from_args(
        build_parser().parse_args(
            [str(embeddings), "--output-dir", str(tmp_path / "plots"), "--no-raw-diagnostic"]
        )
    )

    assert result["event"] is None
    assert result["num_trajectory_series"] == 2
    assert {Path(path).name for path in result["output_paths"]} == {
        "latent_teacher_drift_fraction.pdf",
        "latent_teacher_drift_spaghetti_fraction.pdf",
        "latent_teacher_drift_window_summary_fraction.pdf",
    }
    table = latent_teacher_drift.load_latent_embedding(embeddings)
    series, skipped, _ = latent_teacher_drift._trajectory_series(
        table, event=None, normalization="raw", time_axis="timesteps"
    )
    assert skipped == []
    assert [item.relative_time.tolist() for item in series] == [[0.0, 1.0, 2.0]] * 2


def test_plot_latent_teacher_drift_event_spec_file(tmp_path: Path) -> None:
    embeddings = tmp_path / "M_d.npz"
    _write_teacher_drift_embeddings(embeddings, config_id="M_d")
    spec = tmp_path / "event.yaml"
    spec.write_text(
        "column: delta_d_max\nthreshold: 0.02\nlabel: onset\nslug: onset\n",
        encoding="utf-8",
    )
    args = build_parser().parse_args(
        [
            str(embeddings),
            "--output-dir",
            str(tmp_path / "plots"),
            "--event-spec",
            str(spec),
            "--no-raw-diagnostic",
            "--time-axis",
            "timesteps",
        ]
    )

    result = run_from_args(args)

    names = {Path(path).name for path in result["output_paths"]}
    assert "latent_teacher_drift_since_onset.pdf" in names
    assert result["event"]["label"] == "onset"


def _write_event_spec(path: Path, **overrides: object) -> Path:
    spec = {
        "column": "delta_d_max",
        "threshold": 0.02,
        "label": "crack init",
        "slug": "crack_init",
        **overrides,
    }
    path.write_text(
        "".join(f"{key}: {value!r}\n" if isinstance(value, str) else f"{key}: {value}\n"
                for key, value in spec.items()),
        encoding="utf-8",
    )
    return path

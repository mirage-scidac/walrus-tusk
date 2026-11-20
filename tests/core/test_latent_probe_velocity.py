from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from walrus_tusk.cli.plot_latent_velocity import build_parser as build_velocity_parser
from walrus_tusk.cli.plot_latent_velocity import run_from_args as run_velocity_from_args
from walrus_tusk.core.latent_events import EventSpec
from walrus_tusk.core.latent_probe import probe_latent_decodability
from walrus_tusk.core import latent_velocity
from walrus_tusk.core.latent_velocity import plot_latent_velocity


CRACK_EVENT = EventSpec(
    column="delta_d_max",
    threshold=0.02,
    label="crack init",
    slug="crack_init",
)


def _write_probe_embeddings(path: Path) -> None:
    trajectory_id = np.asarray(["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4)
    timestep = np.asarray([0, 1, 2, 3] * 4, dtype=np.int64)
    base = np.arange(16, dtype=np.float32)
    embedding = np.stack(
        [
            base,
            np.sin(base),
            np.cos(base),
        ],
        axis=1,
    ).astype(np.float32)
    damage_max = np.tile(np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32), 4)
    np.savez_compressed(
        path,
        embedding=embedding,
        trajectory_id=trajectory_id,
        timestep=timestep,
        damage_max=damage_max,
        metadata_json=np.asarray(json.dumps({"config_id": "probe_demo"})),
    )


def _write_velocity_embeddings(path: Path, *, config_id: str, scale: float) -> None:
    trajectory_id = []
    timestep = []
    embedding = []
    embedding_kind = []
    delta_d_max = []
    for trajectory in ("a", "b"):
        for step in range(4):
            trajectory_id.append(trajectory)
            timestep.append(step)
            embedding.append([scale * step, scale * step * step])
            embedding_kind.append("autoregressive")
            delta_d_max.append(0.03 if step == 1 else 0.0)
    np.savez_compressed(
        path,
        embedding=np.asarray(embedding, dtype=np.float32),
        trajectory_id=np.asarray(trajectory_id),
        timestep=np.asarray(timestep, dtype=np.int64),
        embedding_kind=np.asarray(embedding_kind),
        delta_d_max=np.asarray(delta_d_max, dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": config_id})),
    )


def test_probe_latent_decodability_writes_csv(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    output_csv = tmp_path / "probe.csv"
    _write_probe_embeddings(embeddings)

    result = probe_latent_decodability(
        embedding_files=[embeddings],
        output_csv=output_csv,
        continuous_target="damage_max",
        initiation_column="damage_max",
        initiation_threshold=0.5,
        test_fraction=0.25,
        random_state=1,
    )

    assert output_csv.exists()
    assert result["results"][0]["config_id"] == "probe_demo"
    assert result["results"][0]["continuous_target"] == "damage_max"
    assert result["results"][0]["binary_target"] == "damage_max>=0.5"
    with output_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["config_id"] == "probe_demo"
    assert rows[0]["continuous_target"] == "damage_max"


def test_plot_latent_velocity_renders_png(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    output = tmp_path / "velocity.png"
    _write_probe_embeddings(embeddings)

    result = plot_latent_velocity(
        embedding_files=[embeddings],
        output_path=output,
        max_trajectories=2,
        initiation_column="damage_max",
        initiation_threshold=0.5,
    )

    assert Path(result["output_path"]).exists()
    assert output.read_bytes().startswith(b"\x89PNG")
    assert result["initiation_marker"] == "damage_max>=0.5"
    assert result["trajectories"]["probe_demo"] == ["a", "b"]


def test_plot_latent_velocity_renders_aligned_collection_for_three_models(
    tmp_path: Path,
) -> None:
    files = []
    for index, config_id in enumerate(("M_d", "M_du", "M_extra"), start=1):
        path = tmp_path / f"{config_id}.npz"
        _write_velocity_embeddings(path, config_id=config_id, scale=float(index))
        files.append(path)

    result = plot_latent_velocity(
        embedding_files=files,
        output_dir=tmp_path / "velocity_plots",
        event=CRACK_EVENT,
        window_start=0,
        window_end=2,
    )

    assert result["config_ids"] == ["M_d", "M_du", "M_extra"]
    assert result["aligned_to_event"] is True
    assert result["event"]["slug"] == "crack_init"
    output_names = {Path(path).name for path in result["output_paths"]}
    assert output_names == {
        "latent_velocity_since_crack_init.pdf",
        "latent_velocity_spaghetti_since_crack_init.pdf",
        "latent_velocity_window_summary.pdf",
    }
    for output_path in result["output_paths"]:
        rendered = Path(output_path)
        assert rendered.exists()
        assert rendered.read_bytes().startswith(b"%PDF")


def test_plot_latent_velocity_caps_aligned_series_after_crack_init(
    tmp_path: Path,
    monkeypatch,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_velocity_embeddings(embeddings, config_id="M_d", scale=1.0)
    aggregate_calls: list[dict[str, object]] = []
    spaghetti_calls: list[dict[str, object]] = []

    def fake_plot_aggregate(**kwargs):
        aggregate_calls.append(kwargs)
        return kwargs["output_path"]

    def fake_plot_spaghetti(**kwargs):
        spaghetti_calls.append(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(latent_velocity, "_plot_aggregate", fake_plot_aggregate)
    monkeypatch.setattr(latent_velocity, "_plot_spaghetti", fake_plot_spaghetti)
    monkeypatch.setattr(
        latent_velocity,
        "_plot_window_summary",
        lambda **kwargs: kwargs["output_path"],
    )

    result = plot_latent_velocity(
        embedding_files=[embeddings],
        output_dir=tmp_path / "velocity_plots",
        event=CRACK_EVENT,
        max_trajectory_length=1,
        window_start=0,
        window_end=1,
    )

    assert result["max_trajectory_length"] == 1
    series = aggregate_calls[0]["series"]
    assert [item.relative_timestep.tolist() for item in series] == [
        [0.0, 1.0],
        [0.0, 1.0],
    ]
    assert [item.velocity.shape[0] for item in series] == [2, 2]
    assert spaghetti_calls[0]["use_relative_time"] is True


def test_probe_latent_decodability_requires_continuous_target(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_probe_embeddings(embeddings)

    with pytest.raises(ValueError, match="damage_max"):
        probe_latent_decodability(embedding_files=[embeddings])


def test_plot_latent_velocity_without_event_is_unaligned(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_velocity_embeddings(embeddings, config_id="M_d", scale=1.0)

    result = plot_latent_velocity(
        embedding_files=[embeddings],
        output_dir=tmp_path / "velocity_plots",
    )

    assert result["aligned_to_event"] is False
    assert {Path(path).name for path in result["output_paths"]} == {
        "latent_velocity.pdf",
        "latent_velocity_spaghetti.pdf",
    }


def test_plot_latent_velocity_cli_deprecated_align_matches_event_spec(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_velocity_embeddings(embeddings, config_id="M_d", scale=1.0)

    with pytest.warns(FutureWarning, match="align-to-crack-init is deprecated"):
        old = run_velocity_from_args(
            build_velocity_parser().parse_args(
                [
                    str(embeddings),
                    "--output-dir",
                    str(tmp_path / "old"),
                    "--align-to-crack-init",
                    "--window-start",
                    "0",
                    "--window-end",
                    "2",
                ]
            )
        )
    new = run_velocity_from_args(
        build_velocity_parser().parse_args(
            [
                str(embeddings),
                "--output-dir",
                str(tmp_path / "new"),
                "--event-spec",
                str(_write_event_spec(tmp_path / "crack_init.yaml", op=">=")),
                "--window-start",
                "0",
                "--window-end",
                "2",
            ]
        )
    )

    assert old["event"] == new["event"]
    assert old["event"]["op"] == ">="
    assert sorted(Path(path).name for path in old["output_paths"]) == sorted(
        Path(path).name for path in new["output_paths"]
    )
    assert "latent_velocity_since_crack_init.pdf" in {
        Path(path).name for path in new["output_paths"]
    }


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


def test_plot_latent_velocity_cli_deprecated_cutoff_without_align_is_ignored(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_velocity_embeddings(embeddings, config_id="M_d", scale=1.0)

    with pytest.warns(FutureWarning, match="no effect"):
        result = run_velocity_from_args(
            build_velocity_parser().parse_args(
                [
                    str(embeddings),
                    "--output-dir",
                    str(tmp_path / "plots"),
                    "--crack-init-delta-cutoff",
                    "0.02",
                ]
            )
        )

    assert result["event"] is None

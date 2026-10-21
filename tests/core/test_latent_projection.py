from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from walrus_tusk.cli.plot_latent_projection import build_parser, run_plot_latent_projection
from walrus_tusk.cli.inspect_latents import inspect_latents
from walrus_tusk.core import latent_projection
from walrus_tusk.core.latent_projection import (
    CRACK_INIT_POST_LABEL,
    CRACK_INIT_PRE_LABEL,
    _crack_init_labels,
    _embedding_kind_marker,
    _embedding_kind_label,
    _pca_2d,
    _plot_manuscript_figure,
    _plot_manuscript_embedding_kind_figure,
    load_latent_embedding,
    plot_latent_projection,
)


def _write_embeddings(path: Path, *, config_id: str, offset: float = 0.0) -> None:
    embedding = np.asarray(
        [
            [0.0 + offset, 0.0, 1.0],
            [1.0 + offset, 0.5, 1.0],
            [2.0 + offset, 0.0, 1.0],
            [3.0 + offset, 0.5, 1.0],
        ],
        dtype=np.float32,
    )
    np.savez_compressed(
        path,
        embedding=embedding,
        trajectory_id=np.asarray(["a", "a", "b", "b"]),
        timestep=np.asarray([2, 3, 2, 3], dtype=np.int64),
        g_c_mean=np.asarray([0.6, 0.6, 0.8, 0.8], dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": config_id})),
    )


def _write_teacher_forced_embeddings(path: Path) -> None:
    np.savez_compressed(
        path,
        embedding=np.asarray(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.5, 1.0],
                [0.1, 0.1, 1.0],
                [1.2, 0.4, 1.0],
            ],
            dtype=np.float32,
        ),
        trajectory_id=np.asarray(["a", "a", "a", "a"]),
        timestep=np.asarray([2, 3, 2, 3], dtype=np.int64),
        embedding_kind=np.asarray(
            [
                "autoregressive",
                "autoregressive",
                "teacher_forced",
                "teacher_forced",
            ]
        ),
        paired_latent_l2=np.asarray([0.1, 0.2, 0.1, 0.2], dtype=np.float32),
        latent_l2_to_teacher=np.asarray([0.1, 0.2, 0.0, 0.0], dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": "teacher_demo"})),
    )


def _write_crack_init_embeddings(path: Path) -> None:
    np.savez_compressed(
        path,
        embedding=np.asarray(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.5, 1.0],
                [2.0, 0.0, 1.0],
                [3.0, 0.5, 1.0],
                [4.0, 0.0, 1.0],
                [5.0, 0.5, 1.0],
            ],
            dtype=np.float32,
        ),
        trajectory_id=np.asarray(["a", "a", "a", "b", "b", "b"]),
        timestep=np.asarray([2, 3, 4, 2, 3, 4], dtype=np.int64),
        delta_d_max=np.asarray([0.0, 0.03, 0.01, 0.0, 0.01, 0.02], dtype=np.float32),
        metadata_json=np.asarray(json.dumps({"config_id": "crack_demo"})),
    )


def _write_long_paired_embeddings(path: Path) -> None:
    timesteps = np.asarray([4, 2, 3, 4, 2, 3, 4, 2, 3], dtype=np.int64)
    trajectory_id = np.asarray(["a", "a", "a", "a", "a", "a", "b", "b", "b"])
    embedding_kind = np.asarray(
        [
            "autoregressive",
            "autoregressive",
            "autoregressive",
            "teacher_forced",
            "teacher_forced",
            "teacher_forced",
            "autoregressive",
            "autoregressive",
            "autoregressive",
        ]
    )
    embedding = np.stack(
        [
            np.arange(timesteps.shape[0], dtype=np.float32),
            timesteps.astype(np.float32),
            np.ones(timesteps.shape[0], dtype=np.float32),
        ],
        axis=1,
    )
    np.savez_compressed(
        path,
        embedding=embedding,
        trajectory_id=trajectory_id,
        timestep=timesteps,
        embedding_kind=embedding_kind,
        metadata_json=np.asarray(json.dumps({"config_id": "long_demo"})),
    )


def test_plot_latent_projection_renders_pca_colorings(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_embeddings(first, config_id="M_d")
    _write_embeddings(second, config_id="M_du", offset=1.0)

    result = plot_latent_projection(
        embedding_files=[first, second],
        output_dir=tmp_path / "plots",
        include_umap=False,
    )

    assert result["config_ids"] == ["M_d", "M_du"]
    assert result["physical_column"] == "g_c_mean"
    output_paths = [Path(path) for path in result["output_paths"]]
    assert {path.name for path in output_paths} == {
        "latent_pca_trajectory.pdf",
        "latent_pca_timestep.pdf",
        "latent_pca_g_c_mean.pdf",
        "latent_pca_manuscript_autoregressive_M_d.pdf",
        "latent_pca_manuscript_autoregressive_M_du.pdf",
    }
    for path in output_paths:
        assert path.exists()
        assert path.read_bytes().startswith(b"%PDF")


def test_plot_latent_projection_renders_embedding_kind_coloring(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "teacher_forced.npz"
    _write_teacher_forced_embeddings(embeddings)

    result = plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        include_umap=False,
    )

    output_names = {Path(path).name for path in result["output_paths"]}
    assert result["embedding_kind"] == "autoregressive"
    assert result["physical_columns"] == ["paired_latent_l2"]
    assert result["resolved_projection_fit_kinds"] == ["teacher_forced"]
    assert output_names == {
        "latent_pca_trajectory.pdf",
        "latent_pca_timestep.pdf",
        "latent_pca_embedding_kind.pdf",
        "latent_pca_paired_latent_l2.pdf",
        "latent_pca_manuscript_autoregressive_teacher_demo.pdf",
        "latent_pca_manuscript_teacher_forced_teacher_demo.pdf",
        "latent_pca_manuscript_embedding_kind_teacher_demo.pdf",
    }


def test_plot_latent_projection_renders_manuscript_grid(tmp_path: Path) -> None:
    files = []
    for config_id in ("M_d", "M_du", "M_dH"):
        path = tmp_path / f"{config_id}.npz"
        _write_teacher_forced_embeddings(path)
        with np.load(path) as payload:
            data = dict(payload)
        data["metadata_json"] = np.asarray(json.dumps({"config_id": config_id}))
        data["delta_d_max"] = np.asarray([0.0, 0.03, 0.0, 0.03], dtype=np.float32)
        np.savez_compressed(path, **data)
        files.append(path)

    result = plot_latent_projection(
        embedding_files=files,
        output_dir=tmp_path / "plots",
        include_umap=False,
        descr="demo",
    )

    grid = tmp_path / "plots" / "latent_pca_manuscript_grid_demo.pdf"
    assert str(grid) in result["output_paths"]
    assert grid.read_bytes().startswith(b"%PDF")


def test_embedding_kind_marker_and_label_mapping() -> None:
    assert _embedding_kind_marker("autoregressive") == "o"
    assert _embedding_kind_marker("teacher_forced") == "^"
    assert _embedding_kind_marker("custom_kind") == "s"
    assert _embedding_kind_label("teacher_forced") == "teacher forced"


def test_plot_latent_projection_can_filter_to_autoregressive_rows(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "teacher_forced.npz"
    _write_teacher_forced_embeddings(embeddings)

    result = plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        physical_column="paired_latent_l2",
        include_umap=False,
        embedding_kind="autoregressive",
    )

    output_names = {Path(path).name for path in result["output_paths"]}
    assert result["embedding_kind"] == "autoregressive"
    assert result["resolved_projection_fit_kinds"] == ["teacher_forced"]
    assert output_names == {
        "latent_pca_trajectory.pdf",
        "latent_pca_timestep.pdf",
        "latent_pca_embedding_kind.pdf",
        "latent_pca_paired_latent_l2.pdf",
        "latent_pca_manuscript_autoregressive_teacher_demo.pdf",
        "latent_pca_manuscript_teacher_forced_teacher_demo.pdf",
        "latent_pca_manuscript_embedding_kind_teacher_demo.pdf",
    }


def test_plot_latent_projection_renders_crack_init_coloring(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "crack_init.npz"
    _write_crack_init_embeddings(embeddings)

    result = plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        include_umap=False,
        crack_init_delta_cutoff=0.02,
    )

    output_names = {Path(path).name for path in result["output_paths"]}
    assert result["crack_init_status"] == "rendered"
    assert result["crack_init_delta_cutoff"] == 0.02
    assert output_names == {
        "latent_pca_trajectory.pdf",
        "latent_pca_timestep.pdf",
        "latent_pca_delta_d_max.pdf",
        "latent_pca_crack_init.pdf",
        "latent_pca_manuscript_autoregressive_crack_demo.pdf",
    }


def test_crack_init_labels_split_each_trajectory(tmp_path: Path) -> None:
    embeddings = tmp_path / "crack_init.npz"
    _write_crack_init_embeddings(embeddings)
    table = latent_projection.load_latent_embedding(embeddings)

    labels = _crack_init_labels(table, delta_cutoff=0.02)

    assert labels.tolist() == [
        CRACK_INIT_PRE_LABEL,
        CRACK_INIT_POST_LABEL,
        CRACK_INIT_POST_LABEL,
        CRACK_INIT_PRE_LABEL,
        CRACK_INIT_PRE_LABEL,
        CRACK_INIT_PRE_LABEL,
    ]


def test_projection_fit_kind_is_independent_from_plotted_embedding_kind(
    tmp_path: Path,
    monkeypatch,
) -> None:
    embeddings = tmp_path / "teacher_forced.npz"
    _write_teacher_forced_embeddings(embeddings)
    rendered: list[dict[str, object]] = []

    def fake_plot_projection_grid(**kwargs):
        rendered.append(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(
        latent_projection,
        "_plot_projection_grid",
        fake_plot_projection_grid,
    )

    result = latent_projection.plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        include_umap=False,
        embedding_kind="autoregressive",
        projection_fit_kind="teacher_forced",
    )

    assert result["embedding_kind"] == "autoregressive"
    assert result["resolved_projection_fit_kinds"] == ["teacher_forced"]
    by_mode = {str(call["color_mode"]): call for call in rendered}
    trajectory_table = by_mode["trajectory"]["tables"][0]
    embedding_kind_table = by_mode["embedding_kind"]["tables"][0]
    assert set(trajectory_table.embedding_kind.tolist()) == {"autoregressive"}
    assert set(embedding_kind_table.embedding_kind.tolist()) == {
        "autoregressive",
        "teacher_forced",
    }

    with np.load(embeddings) as payload:
        embedding = np.asarray(payload["embedding"], dtype=np.float32)
        kinds = np.asarray(payload["embedding_kind"], dtype=str)
    expected_projection = _pca_2d(
        embedding,
        fit_mask=kinds == "teacher_forced",
    )[kinds == "autoregressive"]
    np.testing.assert_allclose(
        by_mode["trajectory"]["projections"][0],
        expected_projection,
    )


def test_plot_latent_projection_caps_each_trajectory_stream(
    tmp_path: Path,
    monkeypatch,
) -> None:
    embeddings = tmp_path / "long_paired.npz"
    _write_long_paired_embeddings(embeddings)
    rendered: list[dict[str, object]] = []

    def fake_plot_projection_grid(**kwargs):
        rendered.append(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(
        latent_projection,
        "_plot_projection_grid",
        fake_plot_projection_grid,
    )

    result = latent_projection.plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        include_umap=False,
        embedding_kind="all",
        max_trajectory_length=2,
    )

    assert result["max_trajectory_length"] == 2
    by_mode = {str(call["color_mode"]): call for call in rendered}
    trajectory_table = by_mode["trajectory"]["tables"][0]
    embedding_kind_table = by_mode["embedding_kind"]["tables"][0]
    assert trajectory_table.timestep.tolist() == [2, 3, 2, 3, 2, 3]
    assert embedding_kind_table.timestep.tolist() == [2, 3, 2, 3, 2, 3]
    for table in [trajectory_table, embedding_kind_table]:
        for trajectory in sorted(set(table.trajectory_id.tolist())):
            for kind in sorted(set(table.embedding_kind.tolist())):
                mask = (table.trajectory_id == trajectory) & (
                    table.embedding_kind == kind
                )
                assert int(np.count_nonzero(mask)) <= 2
    assert by_mode["trajectory"]["projections"][0].shape == (6, 2)


def test_plot_latent_projection_rejects_invalid_max_trajectory_length(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_embeddings(embeddings, config_id="demo")

    try:
        plot_latent_projection(
            embedding_files=[embeddings],
            output_dir=tmp_path / "plots",
            max_trajectory_length=0,
        )
    except ValueError as exc:
        assert "max_trajectory_length" in str(exc)
    else:
        raise AssertionError("Expected invalid max_trajectory_length to fail")


def test_plot_latent_projection_cli_runner_accepts_physical_column(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_embeddings(embeddings, config_id="demo")

    parser = build_parser()
    args = parser.parse_args(
        [
            str(embeddings),
            "--output-dir",
            str(tmp_path / "plots"),
            "--physical-column",
            "g_c_mean",
            "--no-umap",
            "--max-trajectory-length",
            "100",
        ]
    )

    assert args.physical_column == "g_c_mean"
    assert args.max_trajectory_length == 100
    result = run_plot_latent_projection(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_dir=Path(args.output_dir),
        physical_column=args.physical_column,
        include_umap=not args.no_umap,
        embedding_kind="all",
        projection_fit_kind="auto",
        max_trajectory_length=args.max_trajectory_length,
    )

    assert result["physical_column"] == "g_c_mean"
    assert result["max_trajectory_length"] == 100
    assert len(result["output_paths"]) == 4


def test_plot_latent_projection_renders_manuscript_figures_with_descr(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "teacher_forced.npz"
    _write_teacher_forced_embeddings(embeddings)

    result = plot_latent_projection(
        embedding_files=[embeddings],
        output_dir=tmp_path / "plots",
        include_umap=False,
        descr="run-a",
    )

    output_names = {Path(path).name for path in result["output_paths"]}
    assert "latent_pca_manuscript_autoregressive_teacher_demo_run-a.pdf" in output_names
    assert "latent_pca_manuscript_teacher_forced_teacher_demo_run-a.pdf" in output_names
    assert "latent_pca_manuscript_embedding_kind_teacher_demo_run-a.pdf" in output_names
    assert result["descr"] == "run-a"


def test_plot_manuscript_figure_colors_by_time_and_marks_crack_init_stage(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "crack_init.npz"
    _write_crack_init_embeddings(embeddings)
    table = load_latent_embedding(embeddings)
    projection = _pca_2d(table.embedding)
    output_path = tmp_path / "manuscript.png"

    rendered = _plot_manuscript_figure(
        table=table,
        projection=projection,
        embedding_kind="autoregressive",
        projection_name="pca",
        crack_init_delta_cutoff=0.02,
        output_path=output_path,
    )

    assert rendered == output_path
    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"\x89PNG")


def test_plot_manuscript_figure_returns_none_for_absent_embedding_kind(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_embeddings(embeddings, config_id="demo")
    table = load_latent_embedding(embeddings)
    projection = _pca_2d(table.embedding)

    rendered = _plot_manuscript_figure(
        table=table,
        projection=projection,
        embedding_kind="teacher_forced",
        projection_name="pca",
        crack_init_delta_cutoff=0.02,
        output_path=tmp_path / "manuscript.png",
    )

    assert rendered is None


def test_plot_manuscript_embedding_kind_figure_colors_by_kind_marks_crack_stage(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "teacher_forced.npz"
    _write_teacher_forced_embeddings(embeddings)
    table = load_latent_embedding(embeddings)
    projection = _pca_2d(table.embedding)
    output_path = tmp_path / "manuscript_embedding_kind.png"

    rendered = _plot_manuscript_embedding_kind_figure(
        table=table,
        projection=projection,
        projection_name="pca",
        crack_init_delta_cutoff=0.02,
        output_path=output_path,
    )

    assert rendered == output_path
    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"\x89PNG")


def test_plot_manuscript_embedding_kind_figure_returns_none_for_single_kind(
    tmp_path: Path,
) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_embeddings(embeddings, config_id="demo")
    table = load_latent_embedding(embeddings)
    projection = _pca_2d(table.embedding)

    rendered = _plot_manuscript_embedding_kind_figure(
        table=table,
        projection=projection,
        projection_name="pca",
        crack_init_delta_cutoff=0.02,
        output_path=tmp_path / "manuscript_embedding_kind.png",
    )

    assert rendered is None


def test_inspect_latents_lists_plottable_columns(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.npz"
    _write_embeddings(embeddings, config_id="demo")

    result = inspect_latents(embedding_file=embeddings)

    assert result["config_id"] == "demo"
    assert result["rows"] == 4
    assert result["embedding_dim"] == 3
    assert "g_c_mean" in result["plottable_columns"]

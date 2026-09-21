from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from walrus_tusk.cli.plot_latent_teacher_drift import (
    build_parser,
    run_plot_latent_teacher_drift,
)
from walrus_tusk.core.latent_teacher_drift import plot_latent_teacher_drift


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


def test_plot_latent_teacher_drift_renders_outputs(tmp_path: Path) -> None:
    first = tmp_path / "M_d.npz"
    second = tmp_path / "M_du.npz"
    _write_teacher_drift_embeddings(first, config_id="M_d")
    _write_teacher_drift_embeddings(second, config_id="M_du", scale=2.0)

    result = plot_latent_teacher_drift(
        embedding_files=[first, second],
        output_dir=tmp_path / "plots",
        crack_init_delta_cutoff=0.02,
        normalization="teacher-step",
        window_start=0,
        window_end=1,
        include_raw_diagnostic=True,
    )

    assert result["config_ids"] == ["M_d", "M_du"]
    assert result["normalization"] == "teacher-step"
    assert result["num_trajectory_series"] == 4
    output_names = {Path(path).name for path in result["output_paths"]}
    assert output_names == {
        "latent_teacher_drift_since_crack_init.pdf",
        "latent_teacher_drift_spaghetti.pdf",
        "latent_teacher_drift_window_summary.pdf",
        "latent_teacher_drift_since_crack_init_raw.pdf",
    }
    for path in result["output_paths"]:
        rendered = Path(path)
        assert rendered.exists()
        assert rendered.read_bytes().startswith(b"%PDF")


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
        ]
    )

    result = run_plot_latent_teacher_drift(
        embedding_files=[Path(path) for path in args.embedding_files],
        output_dir=Path(args.output_dir),
        crack_init_delta_cutoff=args.crack_init_delta_cutoff,
        normalization=args.normalization,
        spread=args.spread,
        window_start=args.window_start,
        window_end=args.window_end,
        include_raw_diagnostic=args.include_raw_diagnostic,
    )

    assert result["normalization"] == "raw"
    assert result["spread"] == "minmax"
    assert len(result["raw_diagnostic_paths"]) == 0

from __future__ import annotations

from pathlib import Path

import numpy as np

import walrus_tusk


def test_public_api_exports_user_facing_symbols() -> None:
    for name in (
        "RolloutResult",
        "RolloutVisualization",
        "WalrusPredictor",
        "export_model_bundle",
        "render_rollout_video",
        "render_rollout_visuals",
        "render_walrus_config",
        "run_finetune",
        "run_rollout",
        "run_rollout_from_checkpoint",
    ):
        assert hasattr(walrus_tusk, name)


def test_rollout_visualization_renders_through_public_video_function(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ypred = tmp_path / "ypred_sample.npy"
    yref = tmp_path / "yref_sample.npy"
    np.save(ypred, np.zeros((1, 1, 2, 2, 1), dtype=np.float32))
    np.save(yref, np.zeros((1, 1, 2, 2, 1), dtype=np.float32))
    calls = []

    def fake_render_rollout_video(**kwargs):
        calls.append(kwargs)
        kwargs["output_path"].write_bytes(b"ok")
        return kwargs["output_path"]

    import walrus_tusk.api as api_mod

    monkeypatch.setattr(api_mod, "render_rollout_video", fake_render_rollout_video)

    viz = walrus_tusk.RolloutVisualization.from_dumps(ypred_path=ypred)
    rendered = viz.render_video(output_path=tmp_path / "out.mp4", channel_index=2)

    assert rendered == tmp_path / "out.mp4"
    assert calls[0]["ypred_path"] == ypred.resolve()
    assert calls[0]["yref_path"] == yref.resolve()
    assert calls[0]["channel_index"] == 2

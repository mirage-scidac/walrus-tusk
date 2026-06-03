from __future__ import annotations

from pathlib import Path

import numpy as np

from walrus_tusk.core.rollout import RolloutResult


def test_rollout_result_saves_compare_dumps(tmp_path: Path) -> None:
    result = RolloutResult(
        fields={"damage": np.ones((1, 2, 3, 4), dtype=np.float32)},
        references={"damage": np.zeros((1, 2, 3, 4), dtype=np.float32)},
    )

    paths = result.save_compare_dumps(tmp_path, prefix="sample0")

    assert paths["ypred"].name == "ypred_sample0.npy"
    assert paths["yref"].name == "yref_sample0.npy"
    assert np.load(paths["ypred"]).shape == (1, 2, 3, 4, 1)
    assert np.load(paths["yref"]).shape == (1, 2, 3, 4, 1)


def test_rollout_result_exposes_predicted_fields_by_label() -> None:
    damage = np.ones((1, 2, 3, 4), dtype=np.float32)
    result = RolloutResult(fields={"damage": damage})

    assert "damage" in result
    assert list(result.keys()) == ["damage"]
    np.testing.assert_array_equal(result["damage"], damage)


def test_rollout_result_create_visuals_uses_existing_renderer(tmp_path: Path, monkeypatch) -> None:
    result = RolloutResult(
        fields={"damage": np.ones((1, 2, 3, 4), dtype=np.float32)},
        references={"damage": np.zeros((1, 2, 3, 4), dtype=np.float32)},
    )
    calls = []

    def fake_render_video(**kwargs):
        calls.append(kwargs)
        output_path = kwargs["output_path"]
        output_path.write_bytes(b"ok")
        return output_path

    import walrus_tusk.core.rollout_visualization as viz_mod

    monkeypatch.setattr(viz_mod, "render_video", fake_render_video)

    rendered = result.create_visuals(
        output_dir=tmp_path,
        field="damage",
        formats=["mp4"],
        prefix="sample0",
    )

    assert rendered == [tmp_path.resolve() / "ypred_sample0_damage_comparison.mp4"]
    assert rendered[0].exists()
    assert calls[0]["channel_index"] == 0

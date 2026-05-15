from walrus_tusk.core.rollout import RolloutResult


def test_rollout_result_to_dict_filters_none_fields() -> None:
    result = RolloutResult(fields={"thermal_marker": "t"}, auxiliary={"bc": "x"})
    out = result.to_dict()
    assert out == {"thermal_marker": "t", "auxiliary": {"bc": "x"}}

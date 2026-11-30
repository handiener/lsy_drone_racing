"""Helpers of the cross-evaluation under the real-thrust model."""

import numpy as np

from lsy_drone_racing.control.rl_race import cross_eval as xe


def test_conditions_cover_the_grid_plus_ideal():
    names = [c[0] for c in xe.CONDITIONS]
    assert names[0] == "ideal" and len(names) == 10 and len(set(names)) == 10
    assert {c[1] for c in xe.CONDITIONS[1:]} == {0.88, 0.94, 1.0}
    assert {c[2] for c in xe.CONDITIONS[1:]} == {3.65, 3.85, 4.05}


def test_condition_values_assign_consecutive_worlds_per_condition():
    conditions = (("a", 1.0, 4.2, 0.0), ("b", 0.9, 3.7, 0.7))
    values = xe.condition_values(conditions, per=3)
    np.testing.assert_allclose(values["tc_gain"], [1.0] * 3 + [0.9] * 3)
    np.testing.assert_allclose(values["tc_sag"], [0.0] * 3 + [0.7] * 3)
    np.testing.assert_allclose(values["v_measured"], values["tc_v_rest"])  # noise-free reading


def test_describe_variants_and_summary_table():
    def config(enabled: bool, battery: bool) -> dict:
        return {
            "env": {"thrust_curve": {"enabled": enabled}, "obs": {"battery": battery}},
            "settings": {"seed": 2},
        }

    assert xe.describe(config(False, False)) == ("baseline", 2)
    assert xe.describe(config(True, False)) == ("real", 2)
    assert xe.describe(config(True, True)) == ("real_batt", 2)
    assert xe.describe({"env": {"obs": {}}, "settings": {}}) == ("baseline", 0)  # old runs
    rows = [
        {"variant": "real", "condition": "ideal", "success_rate": s, "crash_rate": 1 - s,
         "mean_success_time": t, "max_x_p95": 2.3}
        for s, t in ((0.9, 14.0), (1.0, 13.0))
    ]  # fmt: skip
    table = xe.summarize(rows)
    assert (
        "| real | ideal | 2 | 95.0 [90.0-100.0] % | 5.0 [0.0-10.0] % | 13.50 [13.00-14.00]" in table
    )

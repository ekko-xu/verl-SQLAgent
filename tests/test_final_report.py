import copy

import pytest
from test_final_tables import fixture

from verl_sqlagent.eval import final_report as final
from verl_sqlagent.eval.tables import DEFAULT


def test_four_arm_results_must_reproduce_all_prior_cells():
    data = fixture(DEFAULT)
    prev = {"panels": copy.deepcopy(data["greedy"])}
    for panel in prev["panels"].values():
        for v in panel["rates"].values():
            v["correct"].pop("3", None)
            v["intervals"] = {a: k for a, k in v["intervals"].items() if "3" not in a}
    final.reproduced(data["greedy"], prev)
    assert "0b 为 33.33%" in "".join(final.overview(data))
    cell = prev["panels"]["test_bird"]["rates"]["all"]
    cell["intervals"]["2-0b"]["estimate"] += 0.0001
    with pytest.raises(ValueError, match="aggregate changed"):
        final.reproduced(data["greedy"], prev)
    cell["n"] -= 1
    with pytest.raises(ValueError, match="denominator"):
        final.reproduced(data["greedy"], prev)


def test_refuse_to_regenerate_over_frozen_output(monkeypatch, tmp_path):
    monkeypatch.setattr(final, "OUT", tmp_path)
    with pytest.raises(FileExistsError):
        final.publish(tmp_path, tmp_path, tmp_path)

import pytest

from verl_sqlagent.eval.panels import PANELS
from verl_sqlagent.eval.schedule import batches, declared, name


def test_exact_inventory_for_frozen_models():
    baseline = batches(["0a", "0b"], list(PANELS), False)
    arm2 = batches(["2"], list(PANELS[:2]), False)
    a = batches(["3"], list(PANELS), False, True)
    b = batches(["2"], [PANELS[-1]], False, True)
    base = batches(["0a", "0b"], ["test_bird"], True)
    expected = {f"{arm}-{key}-greedy.jsonl" for arm in ("0a", "0b", "2", "3") for key in PANELS}
    expected |= {f"{arm}-test_bird-k8.jsonl" for arm in ("0a", "0b", "2", "3")}
    actual = [name(t) for t in baseline + arm2 + a + b + base]
    assert len(actual) == len(expected) == 16 and set(actual) == expected
    assert declared(dict(arms=["2"], splits=["test_spider_real"], k8=False, plus_k8=True)) == b
    assert declared(dict(arms=["2"], splits=list(PANELS[:2]), k8=False)) == arm2


@pytest.mark.parametrize(
    "args",
    [
        (["2", "3"], ["test_bird"], False),
        (["3"], ["train"], False),
        (["2"], ["test_spider"], True),
        (["0a"], ["test_bird"], True, True),
        (["0a", "0b"], ["test_bird"], False, True),
        (["2"], ["test_bird", "test_bird"], False),
    ],
)
def test_reject_mixing_adapters_or_test_and_train(args):
    with pytest.raises(ValueError):
        batches(*args)

"""Synthetic comparisons with known answers, including undefined tool or vote statistics."""

import pytest

from verl_sqlagent.eval import tables
from verl_sqlagent.eval.final_metrics import behavior, counterfactual, sampling
from verl_sqlagent.eval.pairing import BIRD_DIFFICULTY, compare


def fixture(arms):
    models = {}
    sampled = {}
    for j, a in enumerate(arms):
        greedy = {}
        draws = {}
        for i, diff in enumerate(BIRD_DIFFICULTY):
            key = (f"toy{i}", i)
            status = ["ERROR", "EMPTY RESULT", "OK"][i]
            tools = [] if a == "0a" else [{"status": status, "repeated": False}]
            ex = int((i + j) % 3 == 1)
            row = {
                "db_id": key[0],
                "question_id": i,
                "difficulty": diff,
                "is_empty_gold": False,
                "executable": True,
                "ex": ex,
                "status": "OK",
                "trace": tools,
                "events": [{"new_tokens": 14}] * (len(tools) + 1),
                "compliant": True,
                "format_ok": True,
                "grade_ms": 0.25,
            }
            greedy[key] = [row]
            draws[key] = [
                {
                    **row,
                    "draw": d,
                    "ex": int(d <= i + j),
                    "result_hash": "correct" if d <= i + j else "wrong",
                }
                for d in range(1, 9)
            ]
        models[a] = greedy
        sampled[a] = draws
    rec = [
        dict(
            db_id=f"toy{i}",
            question_id=i,
            difficulty=d,
            original_available=True,
            gold_status="OK",
            changed=bool(i),
            arms={a: dict(ex=1, new_ex=int(i > 0)) for a in arms},
        )
        for i, d in enumerate(BIRD_DIFFICULTY)
    ]
    perturbed = counterfactual(rec, arms)
    perturbed["tables"] = {"toy": {"removed": 4}}
    primary = compare(models, "test_bird")
    recovery = behavior(models)
    return {
        "greedy": dict.fromkeys(tables.NAMES, primary),
        "behavior": dict.fromkeys(tables.NAMES, recovery),
        "audit": perturbed,
        "sampling": sampling(sampled, models),
    }


@pytest.mark.parametrize(
    "arms,diffs",
    [
        (tables.DEFAULT, tables.DEFAULT_DIFF),
        (tables.DEFAULT + ("v2",), ("v2-0a", "v2-0b", "v2-2", "v2-3")),
    ],
)
def test_full_markdown_uses_measured_intervals_and_explicit_missing_denominators(arms, diffs):
    z = fixture(arms)
    text = "\n".join(
        tables.panels(z, arms, diffs)
        + tables.recovery(z, arms)
        + tables.sampler(z, arms, diffs)
        + tables.audit(z, arms, diffs)
        + tables.methods()
    )
    for tag in (
        "3-2" if len(arms) == 4 else "v2-3",
        "N/A",
        "20,000",
        "平均调用次数",
        "执行投票@8",
        "重复查询率",
        "Spider-Realistic",
    ):
        assert tag in text
    assert "NaN" not in text and "None" not in text
    assert "N/A" in "".join(tables.sampler({}))
    assert "N/A" in "".join(tables.audit({}))

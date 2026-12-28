"""Native reward-manager function with an audit-only sample identifier."""

from verl_sqlagent.rewards.verl_reward import compute_score as terminal_score
from verl_sqlagent.rl.inputs import key_of


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != "bird_sql" or extra_info.get("split") not in {"train", "val"}:
        raise ValueError("no test data may enter the trainer")
    metrics = terminal_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    return {**metrics, "sql_key": key_of(extra_info)}

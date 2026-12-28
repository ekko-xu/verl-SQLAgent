"""Offline rejection filter only. No generation, provider client or training here."""

import json

from verl_sqlagent.data.prepare_datasets import development_rows
from verl_sqlagent.env.schema_builder import build_prompt
from verl_sqlagent.env.sqlite_sandbox import run_sql
from verl_sqlagent.rewards.verl_reward import compute_score


def _messages(q, path, queries, answer):
    prompt = build_prompt(path, q["question"], q.get("evidence", ""))
    messages = [{"role": "user", "content": prompt}]
    for i, sql in enumerate(queries):
        call = {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "execute_sql", "arguments": json.dumps({"sql": sql})},
        }
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": run_sql(path, sql).observation,
            }
        )
    messages.append({"role": "assistant", "content": answer})
    return messages


def select_trajectories(manifest_path, candidates, *, limit=500):
    """Replay local candidates tagged deepseek. Metadata is not proof of API provenance.

    Accept at most one correct multi-turn answer per verified train question.
    Never copy a candidate's prompt, observations, gold answer or database path.
    """
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("limit must be an integer from 1 to 500")
    allowed = {
        (q["db_id"], q["question_id"]): (q, path)
        for q, path in development_rows(manifest_path, "train")
    }
    selected = []
    used = set()
    for item in candidates:
        if item.get("provider") != "deepseek" or item.get("split") != "train":
            raise ValueError("only DeepSeek candidates from train are eligible")
        key = item["db_id"], item["question_id"]
        if key not in allowed:
            raise ValueError("candidate is outside the train whitelist")
        if key in used:
            continue
        queries, answer = item.get("queries"), item.get("answer")
        if not isinstance(queries, list) or not 1 <= len(queries) <= 4:
            continue
        if any(not isinstance(sql, str) or not sql.strip() for sql in queries):
            continue
        if not isinstance(answer, str) or not answer.rstrip().endswith("</solution>"):
            continue
        q, path = allowed[key]
        score = compute_score(
            "bird_sql",
            answer,
            q,
            {"db_path": str(path), "assistant_turns": len(queries) + 1},
        )
        if not score["ex"]:
            continue
        selected.append(
            {
                "provider": "deepseek",
                "split": "train",
                "db_id": key[0],
                "question_id": key[1],
                "messages": _messages(q, path, queries, answer),
            }
        )
        used.add(key)
        if len(selected) == limit:
            break
    return selected

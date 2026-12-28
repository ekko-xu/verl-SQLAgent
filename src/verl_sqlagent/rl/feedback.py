"""Re-decode the actual masked tokens and distinguish veRL routing errors from SQL calls."""

import json
import math
import re
from collections import Counter, defaultdict, deque

from verl_sqlagent.m1 import runtime as rt
from verl_sqlagent.m1.day0_report import analyze_trace
from verl_sqlagent.m1.gates import read
from verl_sqlagent.m1.measure import segments
from verl_sqlagent.rl.metrics import rows

HEAD = "\n<|im_start|>user\n<tool_response>\n"
TAIL = "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"


def verify_wrapper(text, assistant):
    if not (
        text.startswith(HEAD)
        and text.endswith(TAIL)
        and text.count("<tool_response>") == text.count("</tool_response>") == 1
    ):
        raise ValueError("unexpected feedback boundary")
    body = text[len(HEAD) : -len(TAIL)]
    if body.startswith("Status: OK | Total rows: 0 (EMPTY RESULT)"):
        return "EMPTY RESULT"
    match = re.match(r"Status: (OK|ERROR|EMPTY RESULT)(?=\s|\||$)", body)
    if match:
        return match[1]
    # From ToolAgentLoop._call_tool, before the SQLiteTool lifecycle.
    match = re.fullmatch(r"Unknown function '([^'\n]+)'\. Available tools: \['execute_sql'\]", body)
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", assistant, re.S)
    if match and len(calls) == 1:
        obj = json.loads(calls[0])
        if isinstance(obj, dict) and obj.get("name") == match[1] and match[1] != "execute_sql":
            return None
    raise ValueError("unverified non-SQL feedback")


def reconcile(original, result, arm, decode):
    spans = segments(original["ids"], original["response_mask"], decode)
    if spans != original["spans"] or len(spans) % 2 != 1 or spans[0]["mask"] != 1:
        raise ValueError("original token decoding or boundaries changed")
    calls = []
    rejected = []
    for i, s in enumerate(spans):
        if s["mask"]:
            if any(t in s["text"] for t in ("<tool_response>", "</tool_response>")):
                raise ValueError("observation in assistant segment")
            continue
        state = verify_wrapper(s["text"], spans[i - 1]["text"])
        if state is not None:
            calls.append(state)
            continue
        if (
            result["format"]
            or result["ex"]
            or result["outcome"] != -0.2
            or not math.isclose(
                result["span_end_rewards"][i // 2], -0.01 if arm == "3" else 0.0, abs_tol=1e-7
            )
            or (arm == "3" and result["span_start_advantages"][i // 2] > 0)
        ):
            raise ValueError("routing error not treated as an unsuccessful, invalid turn")
        rejected.append([s["start"], s["end"]])
    if (
        calls != [x["status"] for x in original["sql_trace"]]
        or len(calls) != result["tool_count"]
        or bool(rejected) == bool(result["observation_match"])
    ):
        raise ValueError("unexplained discrepancy between tools and feedback")
    return rejected


def audit_feedback(out, arm, n, model=None):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str((model or rt.MODEL) / "tokenizer.json"))

    def decode(ids):
        return tk.decode(ids, skip_special_tokens=False)

    counts = Counter()
    explained = []
    with (out / "actor-0.jsonl").open() as f:
        for step in range(1, n + 1):
            results = read(out / f"outcomes-{step}.json")
            traces = rows(out / f"traces-{step}.jsonl")
            grads = defaultdict(deque)
            for _ in results:
                g = json.loads(next(f))
                if g["step"] != step:
                    raise ValueError("bad gradient step")
                grads[g["key"]].append(g)
            for slot, (t, r) in enumerate(zip(traces, results, strict=True)):
                rejected = reconcile(t, r, arm, decode)
                m = analyze_trace(t, grads[t["key"]].popleft())
                if m["masked_grad_max"] != 0 or m["mask_ok"] != r["observation_match"]:
                    raise ValueError("mask verification failed")
                counts.update(
                    trajectories=1,
                    sqlite_calls=m["tools"],
                    masked_tokens=m["masked_tokens"],
                    routing_errors=len(rejected),
                    feedback=m["tools"] + len(rejected),
                )
                if rejected:
                    explained.append(
                        {
                            "step": step,
                            "slot": slot,
                            "key": r["key"],
                            "masked_tokens": m["masked_tokens"],
                            "unrecognized_name_spans": rejected,
                            "outcome": r["outcome"],
                            "max_gradient": m["masked_grad_max"],
                        }
                    )
            if any(grads.values()):
                raise ValueError("unpaired gradients")
    return {
        "tokenizer": rt.sha((model or rt.MODEL) / "tokenizer.json"),
        "counts": dict(counts),
        "legacy_flags": len(explained),
        "explained": explained,
        "unexplained": 0,
        "max_observation_gradient": 0.0,
    }


def describe_feedback(arms):
    parts = []
    for a, item in arms.items():
        review = item["feedback"]
        hits = review["explained"]
        if hits:
            n = sum(x["masked_tokens"] for x in hits)
            parts.append(
                f"Arm {a} 的原始检查有 {len(hits)} 条告警。模型调用了不存在的函数，veRL 返回错误消息，没有执行对应的 SQLite 查询。"
                f"复核了函数名、工具执行顺序、掩码、训练梯度与终局扣分。这些轨迹共 {n} 个观察 token，最大绝对梯度为零。"
            )
    parts.append("两臂均已用冻结分词器重新解码全部 token，未发现无法解释的掩码差异。")
    return "".join(parts)

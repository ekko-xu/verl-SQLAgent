"""Report the first tool status against the final EX, including direct answers."""


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def recovery_matrix(records):
    matrix = {state: {"pass": 0, "fail": 0} for state in ("ERROR", "EMPTY RESULT", "OK", "NO TOOL")}
    calls = repeats = turns = trajectories = 0
    for row in records:
        states = ["EMPTY RESULT" if s == "EMPTY" else s for s in row["statuses"]]
        if any(s not in ("ERROR", "EMPTY RESULT", "OK") for s in states):
            raise ValueError("unknown tool status")
        if not 0 <= row["repeats"] <= max(len(states) - 1, 0):
            raise ValueError("invalid repeat count")
        first = states[0] if states else "NO TOOL"
        matrix[first]["pass" if row["ex"] else "fail"] += 1
        turns += row["turns"]
        calls += len(states)
        repeats += row["repeats"]
        trajectories += 1

    for counts in matrix.values():
        counts["total"] = counts["pass"] + counts["fail"]
        counts["pass_rate"] = _ratio(counts["pass"], counts["total"])
    with_tool = trajectories - matrix["NO TOOL"]["total"]
    return {
        "matrix": matrix,
        "trajectories": trajectories,
        "with_tool": with_tool,
        "first_error_rate": _ratio(matrix["ERROR"]["total"], with_tool),
        "first_empty_rate": _ratio(matrix["EMPTY RESULT"]["total"], with_tool),
        "error_to_pass": matrix["ERROR"]["pass_rate"],
        "empty_to_pass": matrix["EMPTY RESULT"]["pass_rate"],
        "mean_turns": _ratio(turns, trajectories),
        "tool_calls": calls,
        "repeats": repeats,
        "repeat_rate": _ratio(repeats, calls),
    }

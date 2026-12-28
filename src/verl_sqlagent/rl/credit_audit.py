"""Verify placement and credit on the actual queue tensors at every update."""

from collections import Counter


def check_credit(traces, fields):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from verl_sqlagent.algo.mt_sql_credit import assistant_spans
    from verl_sqlagent.algo.transport import VOID, encode, estimate, markers, observation_layout

    masks, encoded, actual = [], [], []
    uids = []
    counts = Counter()
    for row, extra in zip(traces, fields, strict=True):
        mask = torch.tensor(row["response_mask"])
        scores = torch.tensor(extra["rewards"], dtype=torch.float32)
        adv = torch.tensor(extra["advantages"], dtype=torch.float32)
        terminal = extra["result"]["score"]
        layout = observation_layout([s["text"] for s in row["spans"] if not s["mask"]])
        codes = markers(row["sql_trace"], layout, terminal)
        native = torch.zeros_like(scores)
        native[-1] = terminal
        torch.testing.assert_close(
            scores, encode(mask, native, codes, terminal), atol=1.0e-7, rtol=0
        )
        kinds = [*codes, VOID if terminal < 0 else None]
        for (a, b), code in zip(assistant_spans(mask), kinds, strict=True):
            if code == VOID:
                counts["void_turns"] += 1
                if torch.any(adv[a:b] > 0):
                    raise ValueError("positive policy advantage on a void turn")
            elif code is not None:
                counts["explorations"] += 1
                counts[f"signal_{code}"] += 1
        masks.append(mask)
        encoded.append(scores)
        actual.append(adv)
        uids.append(row["uid"])
    expected, _ = estimate(
        pad_sequence(encoded, batch_first=True),
        pad_sequence(masks, batch_first=True),
        uids,
        config={"gamma": 0.90, "lam": 0.2},
    )
    measured = pad_sequence(actual, batch_first=True)
    torch.testing.assert_close(expected, measured, atol=1.0e-6, rtol=0)
    return {"max_advantage_error": float((expected - measured).abs().max()), **counts}

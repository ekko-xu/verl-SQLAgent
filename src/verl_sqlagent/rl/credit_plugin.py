"""veRL V1 extension points. Only the training queue carries exploration information."""

import json

import torch
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager

from verl_sqlagent.algo.mt_sql_credit import assistant_spans
from verl_sqlagent.algo.transport import encode, markers, observation_layout


class CreditManager(NaiveRewardManager):
    async def run_single(self, data):
        # This calls the same outcome scorer used by the ordinary Dr. GRPO arm.
        result = await super().run_single(data)
        info = data.non_tensor_batch["extra_info"][-1]
        extra = data.non_tensor_batch["tool_extra_fields"][-1]
        split = info["split"]
        if split != extra["credit_split"] or split not in {"train", "val"}:
            raise ValueError("unexpected credit split")
        if split == "train":
            codes = markers(
                extra.get("sql_trace", []), extra["credit_layout"], result["reward_score"]
            )
            result["reward_extra_info"]["exploration_codes"] = json.dumps(codes, allow_nan=False)
        return result

    @classmethod
    def assemble_rm_scores(cls, data, scores):
        raise RuntimeError("SQL credit requires the verified V1 streaming queue")


class CreditOutput(AgentLoopOutput):
    def as_dict(self):
        fields = super().as_dict()
        extra = fields["extra_fields"]
        r = extra["reward_extra_info"]
        split = extra["credit_split"]
        if split == "train":
            fields["rm_scores"] = encode(
                fields["response_mask"],
                fields["rm_scores"],
                json.loads(r["exploration_codes"]),
                r["score"],
            )
        elif split != "val" or "exploration_codes" in r:
            raise ValueError("unexpected shaped validation reward")
        return fields


class CreditLoop(ToolAgentLoop):
    async def run(self, *args, **kwargs):
        # Native assistant generation, tool invocation, truncation and masks are unchanged.
        result = await super().run(*args, **kwargs)
        split = kwargs["extra_info"]["split"]
        if split not in {"train", "val"}:
            raise ValueError("test data cannot enter this loop")
        result.extra_fields["credit_split"] = split
        if split == "train":
            spans = assistant_spans(torch.tensor(result.response_mask))
            observations = [
                self.tokenizer.decode(
                    result.response_ids[prev[1] : nxt[0]], skip_special_tokens=False
                )
                for prev, nxt in zip(spans[:-1], spans[1:], strict=True)
            ]
            result.extra_fields["credit_layout"] = observation_layout(observations)
        return CreditOutput(**result.model_dump(exclude_unset=True))

"""M1 synthetic wiring fixture only. No policy training or credit-assignment method."""

import os

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from verl_sqlagent.algo.mt_sql_credit import assistant_spans


class MarkerManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score, **kwargs):
        super().__init__(config, tokenizer, compute_score)

    async def run_single(self, data):
        extra = data.non_tensor_batch["tool_extra_fields"][0]
        if data.non_tensor_batch["extra_info"][0]["db_id"] != "synthetic" or [
            t["status"] for t in extra["sql_trace"]
        ] != ["OK", "OK"]:
            raise ValueError("this fixture requires two successful synthetic probes")
        return {
            "reward_score": 1.0,
            "reward_extra_info": {"markers": [0.03, -0.01], "pid": os.getpid()},
        }

    @classmethod
    def assemble_rm_scores(cls, data, scores):
        raise AssertionError("a streaming reward must never enter the batch-only hook")


class ProbeOutput(AgentLoopOutput):
    def as_dict(self):
        fields = super().as_dict()
        markers = fields["extra_fields"]["reward_extra_info"]["markers"]
        spans = assistant_spans(fields["response_mask"])
        for (_, end), marker in zip(spans[:-1], markers, strict=True):
            fields["rm_scores"][end - 1] = marker
        return fields


class WrappedOutputOnly(ToolAgentLoop):
    async def run(self, *args, **kwargs):
        result = await super().run(*args, **kwargs)
        return ProbeOutput(**result.model_dump(exclude_unset=True))

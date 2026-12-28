"""SQLite tool for the inspected veRL lifecycle and offline M0 rollouts."""

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import yaml

from verl_sqlagent.env.sql_normalize import normalize_sql
from verl_sqlagent.env.sqlite_sandbox import run_sql

# A broken veRL installation must fail loudly instead of silently using the mock.
if find_spec("verl") is not None:
    from verl.tools.base_tool import BaseTool
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
else:

    @dataclass
    class ToolResponse:
        text: str | None = None
        image: list | None = None
        video: list | None = None

    class OpenAIFunctionToolSchema:
        def __init__(self, type, function):
            self.type = type
            self.function = SimpleNamespace(**function)

    class BaseTool:
        def __init__(self, config, tool_schema):
            self.config = config
            self.tool_schema = tool_schema

        def get_openai_tool_schema(self):
            return self.tool_schema


class SQLiteTool(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instances: dict[str, tuple[Path, list[dict]]] = {}
        self._busy: set[int] = set()
        self.tokenizer = None
        local = config.get("tokenizer_path") or os.environ.get("SQLAGENT_TOKENIZER_PATH")
        if local:
            from tokenizers import Tokenizer

            path = Path(local)
            self.tokenizer = Tokenizer.from_file(
                str(path / "tokenizer.json" if path.is_dir() else path)
            )

    @classmethod
    def from_config(cls, path: str | Path):
        [tool] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["tools"]
        schema = tool["tool_schema"]
        if tool["config"]["type"] != "native" or schema["function"]["name"] != "execute_sql":
            raise ValueError("expected native execute_sql")
        return cls(tool["config"], OpenAIFunctionToolSchema(**schema))

    async def create(self, instance_id: str | None = None, **kwargs) -> tuple[str, ToolResponse]:
        trusted = kwargs.get("create_kwargs")
        if not isinstance(trusted, Mapping) or not trusted.get("db_path"):
            raise ValueError("trusted create_kwargs.db_path required")
        db_path = Path(trusted["db_path"]).resolve(strict=True)
        if not db_path.is_file():
            raise ValueError("expected SQLite file")
        instance_id = instance_id or uuid4().hex
        if instance_id in self._instances:
            raise ValueError("duplicate instance_id")
        self._instances[instance_id] = (db_path, [])
        return instance_id, ToolResponse(text="")

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        db_path, trace = self._instances[instance_id]
        agent = kwargs.get("agent_data")
        if agent is not None:
            # ToolAgentLoop creates and releases an instance on *each* call.
            # Only the per-rollout extra_fields survive the next turn.
            trace = agent.extra_fields.setdefault("sql_trace", [])
        if id(trace) in self._busy:
            raise RuntimeError("execute_sql requires max_parallel_calls=1")

        args = parameters if isinstance(parameters, Mapping) else {}
        sql = args["sql"] if isinstance(args.get("sql"), str) else ""
        normalized = normalize_sql(sql)
        valid = set(args) == {"sql"} and bool(normalized) and len(trace) < 4
        if valid:
            self._busy.add(id(trace))
            try:
                result = await asyncio.to_thread(
                    run_sql, db_path, sql, preview_only=True, tokenizer=self.tokenizer
                )
            finally:
                self._busy.remove(id(trace))
            status, text = result.status, result.observation
        elif len(trace) >= 4:
            status, text = "ERROR", "Status: ERROR | Four calls used. Submit <solution> now."
        else:
            status, text = "ERROR", "Status: ERROR | Expected only one non-empty sql string."

        record = {
            "call_number": len(trace) + 1,
            "status": status,
            "sql": sql,
            "normalized_sql": normalized,
            "valid_call": valid,
            "repeated": valid
            and any(item["valid_call"] and item["normalized_sql"] == normalized for item in trace),
            "recovered": status == "OK"
            and bool(trace)
            and trace[-1]["valid_call"]
            and trace[-1]["status"] in ("ERROR", "EMPTY RESULT"),
        }
        trace.append(record.copy())
        if agent is not None:
            agent.extra_fields["tool_call_count"] = len(trace)
        return ToolResponse(text=text), 0.0, record

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instances.pop(instance_id, None)

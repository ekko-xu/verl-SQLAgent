import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from verl_sqlagent.tools.sqlite_tool import SQLiteTool

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tools_sqlite.yaml"


@pytest.fixture
def tool():
    return SQLiteTool.from_config(CONFIG)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "sample.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE items (value INTEGER)")
        conn.execute("INSERT INTO items VALUES (8)")
    return str(path)


def test_agent_loop_recreates_instances_but_retains_trace(tool, database):
    async def scenario():
        assert tool.get_openai_tool_schema().function.name == "execute_sql"
        agent = SimpleNamespace(extra_fields={})
        other = SimpleNamespace(extra_fields={})

        async def call(owner, sql):
            instance, _ = await tool.create(create_kwargs={"db_path": database})
            response, score, record = await tool.execute(instance, {"sql": sql}, agent_data=owner)
            assert response.text.startswith("Status:")
            assert score == await tool.calc_reward(instance) == 0.0
            await tool.release(instance)
            await tool.release(instance)
            with pytest.raises(KeyError):
                await tool.execute(instance, {"sql": sql})
            return record

        error = await call(agent, "SELECT bad_column FROM items")
        assert error["status"] == "ERROR" and error["valid_call"]
        ok = await call(agent, "SELECT value FROM items")
        assert ok["status"] == "OK" and ok["recovered"] and not ok["repeated"]
        separate = await call(other, "SELECT value FROM items")
        assert not separate["recovered"] and not separate["repeated"]
        repeated = await call(agent, "  select   value from items;")
        assert repeated["normalized_sql"] == ok["normalized_sql"]
        assert repeated["sql"] != ok["sql"] and repeated["repeated"]
        empty = await call(agent, "SELECT value FROM items LIMIT 0")
        assert empty["status"] == "EMPTY RESULT"
        fifth = await call(agent, "SELECT 1")
        assert fifth["status"] == "ERROR" and not fifth["valid_call"]
        sixth = await call(agent, "SELECT 1")
        assert not sixth["valid_call"] and sixth["call_number"] == 6
        assert agent.extra_fields["tool_call_count"] == 6
        assert agent.extra_fields["sql_trace"] == [error, ok, repeated, empty, fifth, sixth]
        assert other.extra_fields["sql_trace"] == [separate]

    asyncio.run(scenario())


def test_instance_local_trace_and_empty_recovery(tool, database):
    async def scenario():
        instance, _ = await tool.create("local", create_kwargs={"db_path": database})
        with pytest.raises(ValueError, match="duplicate"):
            await tool.create("local", create_kwargs={"db_path": database})
        response, _, _ = await tool.execute(instance, {"sql": "SELECT 1 WHERE 0"})
        assert "EMPTY RESULT" in response.text
        _, _, recovery = await tool.execute(instance, {"sql": "SELECT 1"})
        assert recovery["recovered"]
        recovery["normalized_sql"] = "caller changed its copy"
        _, _, repeat = await tool.execute(instance, {"sql": "SELECT 1;"})
        assert repeat["repeated"] and not repeat["recovered"]
        await tool.release(instance)

    asyncio.run(scenario())


def test_only_dataset_can_choose_db(tool, database):
    async def scenario():
        with pytest.raises(ValueError, match="create_kwargs"):
            await tool.create(db_path=database)
        instance, _ = await tool.create(create_kwargs={"db_path": database})
        for malformed in ({"sql": "SELECT 1", "db_path": "other.sqlite"}, {"sql": 5}, {}):
            response, score, record = await tool.execute(instance, malformed)
            assert response.text.startswith("Status: ERROR")
            assert score == 0.0 and not record["valid_call"]
        response, _, record = await tool.execute(instance, {"sql": "SELECT value FROM items"})
        assert record["status"] == "OK" and "(8,)" in response.text
        assert not record["recovered"]  # A malformed tool call cannot earn recovery credit.
        await tool.release(instance)

    asyncio.run(scenario())

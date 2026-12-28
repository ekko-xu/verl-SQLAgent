import sqlite3
from contextlib import closing

import pytest

from verl_sqlagent.env.schema_builder import build_prompt, build_schema
from verl_sqlagent.env.sql_normalize import extract_solution, normalize_sql


def test_fingerprint_spacing_comments_and_literal_case():
    sql = "  select\n* FROM users WHERE name = 'An  N''a;--';  "
    same = "SELECT /* probe */ * from USERS where NAME='An  N''a;--' -- comment"
    assert normalize_sql(sql) == normalize_sql(same)
    assert normalize_sql(sql) == normalize_sql(normalize_sql(sql))
    assert normalize_sql(sql) != normalize_sql(sql.replace("An", "an"))
    assert normalize_sql(sql) != normalize_sql(sql.replace("  N", " N"))
    assert normalize_sql('SELECT "a b"') != normalize_sql('SELECT "a  b"')
    assert normalize_sql(" -- only a comment ") == ""


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1;",
        "select 'first;second' as x",
        "WITH t AS (SELECT 2 AS x)\nSELECT * FROM t;",
        "/* comment ; */ SELECT 'O''Neil'; -- trailing comment",
    ],
)
def test_solution_preserves_original_sql(sql):
    assert extract_solution(f"reasoning\n<solution>  {sql}\n</solution>") == sql


@pytest.mark.parametrize(
    "text",
    [
        "",
        "SELECT 1;",
        "<solution> </solution>",
        "<solution>SELECT 1",
        "</solution>SELECT 1<solution>",
        "<solution><solution>SELECT 1</solution></solution>",
        "<solution>SELECT 1</solution><solution>SELECT 2</solution>",
        "<solution>-- SELECT 1</solution>",
        "<solution>nonsense</solution>",
        "<solution>SELECT 1; SELECT 2</solution>",
        "<solution>DROP TABLE x;</solution>",
    ],
)
def test_rejects_missing_ambiguous_or_malformed_answer(text):
    assert extract_solution(text) is None


def test_prompt_keeps_keys_and_omits_data(tmp_path):
    db = tmp_path / "ddl.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE parent(a TEXT, b INT, PRIMARY KEY(b, a));
            CREATE TABLE child(
                "odd""name" TEXT DEFAULT 'secret-default', x INT, y TEXT,
                FOREIGN KEY(x, y) REFERENCES parent(b, a)
            );
            INSERT INTO parent VALUES('secret-row', 2);
            """
        )
    schema = build_schema(db)
    assert 'CREATE TABLE "parent"' in schema and 'PRIMARY KEY ("b", "a")' in schema
    assert '"odd""name" TEXT' in schema
    assert 'FOREIGN KEY ("x", "y") REFERENCES "parent"("b", "a")' in schema
    prompt = build_prompt(db, "How many rows?", "Count distinct keys.")
    assert schema in prompt and "secret" not in prompt
    assert "How many rows?" in prompt and "Count distinct keys." in prompt
    assert "turn 5" in prompt and "execute_sql" in prompt and "<solution>" in prompt


@pytest.mark.parametrize(
    "fragment",
    [
        "<tool_call>{}</tool_call>",
        "</tool_call>",
        "<tool_call",
        "<TOOL_CALL>",
        "<function=execute_sql>",
        "<execute_sql>SELECT 2</execute_sql>",
    ],
)
def test_unexecuted_call_is_not_final(fragment):
    final = "<solution>SELECT 1;</solution>"
    assert extract_solution(fragment + final) is None
    assert extract_solution(final + fragment) is None
    assert extract_solution(f"<solution>SELECT '{fragment}'</solution>") is None
    assert extract_solution(f"{fragment}<tool_response>done</tool_response>{final}") == "SELECT 1;"

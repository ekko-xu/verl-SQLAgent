"""Expose column types and relational keys without fetching any sample rows."""

from itertools import groupby
from operator import itemgetter
from pathlib import Path

from .sqlite_sandbox import run_sql

_SCHEMA = """
SELECT t.name, 0 AS kind, c.cid, 0, c.name, c.type, c.pk
FROM sqlite_master AS t CROSS JOIN pragma_table_info(t.name) AS c
WHERE t.type='table' AND t.name NOT GLOB 'sqlite_*'
UNION ALL
SELECT t.name, 1, f.id, f.seq, f."from", f."table", f."to"
FROM sqlite_master AS t CROSS JOIN pragma_foreign_key_list(t.name) AS f
WHERE t.type='table' AND t.name NOT GLOB 'sqlite_*'
ORDER BY 1, 2, 3, 4
"""


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _names(names) -> str:
    return "(" + ", ".join(_quote(name) for name in names) + ")"


def build_schema(db_path: str | Path) -> str:
    """Build compact DDL in table, column and composite-key order."""
    result = run_sql(db_path, _SCHEMA)
    if result.error:
        raise ValueError(f"Cannot read schema: {result.error}")
    ddl = []
    for table, records in groupby(result.rows, key=itemgetter(0)):
        fields, primary = [], []
        foreign = {}
        for _, kind, index, _, name, detail, target in records:
            if kind == 0:
                fields.append(f"{_quote(name)} {detail}".rstrip())
                if target:
                    primary.append((target, name))
            else:
                foreign.setdefault((index, detail), []).append((name, target))
        if primary:
            fields.append("PRIMARY KEY " + _names(name for _, name in sorted(primary)))
        for (_, parent), mapping in foreign.items():
            local, remote = zip(*mapping, strict=True)
            ref = _quote(parent) + (_names(remote) if remote[0] is not None else "")
            fields.append(f"FOREIGN KEY {_names(local)} REFERENCES {ref}")
        ddl.append(f"CREATE TABLE {_quote(table)} ({', '.join(fields)});")
    return "\n".join(ddl)


def build_prompt(db_path: str | Path, question: str, evidence: str = "") -> str:
    return (
        "Answer the question with one read-only SQLite query. "
        "You may use execute_sql(sql) to inspect the database in turns 1-4. "
        "On turn 5 at the latest, submit <solution>SELECT ...;</solution> "
        "without further tool calls.\n"
        f"Schema:\n{build_schema(db_path)}\nEvidence: {evidence or ''}\nQuestion: {question}"
    )

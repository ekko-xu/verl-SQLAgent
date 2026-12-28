"""Day-0 is intentionally self-contained and never opens train, val or test inputs."""

import random
import sqlite3
from contextlib import closing

from verl_sqlagent.data.export_verl_parquet import verl_record, write_records
from verl_sqlagent.data.prompt_budget import MULTI
from verl_sqlagent.env.schema_builder import build_schema
from verl_sqlagent.env.sqlite_sandbox import run_sql
from verl_sqlagent.rewards.ex_grader import encode_rows, result_hash

QUESTIONS = [
    (
        "Which station had the second-highest average reading among accepted entries? "
        "Return station name and that average rounded to two decimals.",
        """SELECT name, ROUND(AVG(reading),2) FROM samples JOIN stations USING(station_id)
        WHERE flag='Y' GROUP BY station_id ORDER BY AVG(reading) DESC LIMIT 1 OFFSET 1""",
    ),
    (
        "For each station, return its name and the number of accepted readings above its own "
        "average accepted reading. Exclude rejected rows from both calculations.",
        """SELECT name, COUNT(*) FROM samples s JOIN stations USING(station_id)
        WHERE flag='Y' AND reading>(SELECT AVG(reading) FROM samples r
        WHERE r.station_id=s.station_id AND r.flag='Y') GROUP BY s.station_id""",
    ),
    (
        "For the station with the highest total of accepted readings, give the percentage of "
        "all its records that were rejected. Return just the percentage rounded to 1 decimal.",
        """SELECT ROUND(100.0*SUM(flag='N')/COUNT(*),1) FROM samples GROUP BY station_id
        ORDER BY SUM(CASE WHEN flag='Y' THEN reading ELSE 0 END) DESC LIMIT 1""",
    ),
    (
        "For each station return its name and the difference between the latest and earliest "
        "accepted reading in day order. Subtract the earliest value from the latest.",
        """SELECT name, (SELECT reading FROM samples s WHERE s.station_id=t.station_id AND flag='Y'
        ORDER BY day DESC LIMIT 1) - (SELECT reading FROM samples s WHERE s.station_id=t.station_id
        AND flag='Y' ORDER BY day LIMIT 1) FROM stations t""",
    ),
    (
        "For each zone return the zone and the name of the station with the most accepted "
        "readings. Break ties by choosing the alphabetically first station.",
        """WITH r AS (SELECT zone,name,ROW_NUMBER() OVER(PARTITION BY zone ORDER BY COUNT(*) DESC,name) n
        FROM stations JOIN samples USING(station_id) WHERE flag='Y' GROUP BY zone,name)
        SELECT zone,name FROM r WHERE n=1""",
    ),
    (
        "List station names whose mean accepted reading exceeds the mean accepted reading of "
        "all samples in their own zone. Return only names.",
        """SELECT name FROM stations a JOIN samples s USING(station_id) WHERE flag='Y'
        GROUP BY a.station_id HAVING AVG(reading)>(SELECT AVG(reading) FROM stations b
        JOIN samples USING(station_id) WHERE b.zone=a.zone AND flag='Y')""",
    ),
    (
        "Among stations with at least three rejected samples, which station had the biggest "
        "range of accepted readings? Return its name and that range.",
        """SELECT name,MAX(reading)-MIN(reading) FROM stations JOIN samples USING(station_id)
        WHERE flag='Y' AND station_id IN (SELECT station_id FROM samples WHERE flag='N'
        GROUP BY station_id HAVING COUNT(*)>=3) GROUP BY station_id ORDER BY 2 DESC LIMIT 1""",
    ),
    (
        "Which day had the second-largest total accepted reading? Return the day and the number "
        "of rejected records on that day. Break ties using earlier days first.",
        """SELECT day,SUM(flag='N') FROM samples GROUP BY day
        ORDER BY SUM(CASE WHEN flag='Y' THEN reading ELSE 0 END) DESC,day LIMIT 1 OFFSET 1""",
    ),
]


def synthetic_data(out):
    db = out / "mini.sqlite"
    if db.exists():
        raise FileExistsError(db)
    rng = random.Random(42)
    with closing(sqlite3.connect(db)) as con, con:
        con.executescript("""
        CREATE TABLE stations(station_id INTEGER PRIMARY KEY, name TEXT, zone TEXT);
        CREATE TABLE samples(station_id INTEGER REFERENCES stations(station_id),
        day INTEGER, reading INTEGER, flag TEXT, PRIMARY KEY(station_id,day));
        """)
        for i, name in enumerate(["Ash", "Cedar", "Pine", "Birch", "Rowan", "Larch", "Oak", "Elm"]):
            con.execute("INSERT INTO stations VALUES(?,?,?)", (i, name, ["East", "West"][i % 2]))
            for day in range(1, 18):
                con.execute(
                    "INSERT INTO samples VALUES(?,?,?,?)",
                    (i, day, rng.randrange(1, 110), "Y" if rng.random() > 0.27 else "N"),
                )
    db.chmod(0o400)
    ddl = build_schema(db)
    rows = []
    for i, (question, sql) in enumerate(QUESTIONS):
        result = run_sql(db, sql)
        if result.status != "OK" or not result.rows:
            raise ValueError(f"invalid fixture {i}: {result.error}")
        q = {
            "split": "train",
            "question_id": i,
            "db_id": "synthetic",
            "gold_rows": encode_rows(result.rows),
            "gold_hash": result_hash(result.rows),
        }
        prompt = (
            MULTI + "Before submitting, call execute_sql to inspect distinct flag values. "
            "A positive flag means accepted and a negative one means rejected. "
            "Check the final query using the tool if needed. Return exactly the requested columns.\n"
            f"Schema:\n{ddl}\nQuestion: {question}"
        )
        rows.append(verl_record(q, db, i, prompt))
    target = out / "mini.parquet"
    write_records(rows, target)
    return target

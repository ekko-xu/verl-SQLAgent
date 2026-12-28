"""Extract only the requested DBs, retaining source and exact logical SQLite hashes."""

import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from receive_data import LOG, RAW, ROOT, check_space, digest

DATABASES = ROOT / "data/processed/databases"


def inventory(group):
    if group == "spider_data":
        rows = pq.read_table(RAW / "spider_dev.parquet").to_pylist()
        return {q["db_id"] for q in rows}, "spider_data/database/", None
    if group == "bird_dev":
        rows = json.loads((RAW / "bird_dev.json").read_bytes())
        return {q["db_id"] for q in rows}, "dev_databases/", "dev_20240627/dev_databases.zip"
    rows = [json.loads(line) for line in (RAW / "bird_train.jsonl").open()]
    return {q["db_id"] for q in rows}, "train_databases/", "train/train_databases.zip"


def save_sqlite(archive, member, path):
    part = path.with_suffix(".sqlite.part")
    check_space(member.file_size)
    h = hashlib.sha256()
    with archive.open(member) as src, part.open("wb") as dst:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
            dst.write(chunk)
    if part.stat().st_size != member.file_size or digest(part) != h.hexdigest():
        raise OSError("SQLite digest mismatch")
    with part.open("rb") as db:
        if db.read(16) != b"SQLite format 3\x00":
            raise ValueError("invalid SQLite header")
    if path.exists() and digest(path) != h.hexdigest():
        raise FileExistsError(path)
    part.chmod(0o400)
    part.replace(path)
    return {
        "file": path.name,
        "size": member.file_size,
        "member": member.filename,
        "sha256": h.hexdigest(),
    }


def extract(group):
    raw = RAW / (group + ".zip")
    meta = json.loads((LOG / (raw.name + ".json")).read_text())
    if digest(raw) != meta["sha256"]:
        raise ValueError("archive SHA-256 mismatch")
    ids, prefix, nested = inventory(group)
    check_space(2**20)
    DATABASES.mkdir(exist_ok=True, parents=True)
    result = {}
    with zipfile.ZipFile(raw) as outer:
        if nested:
            data = io.BytesIO()
            with outer.open(nested) as src:
                shutil.copyfileobj(src, data, length=4 * 1024**2)
            meta["inner_sha256"] = hashlib.sha256(data.getbuffer()).hexdigest()
            archive = zipfile.ZipFile(data)
        else:
            archive = outer
        members = {db: archive.getinfo(f"{prefix}{db}/{db}.sqlite") for db in sorted(ids)}
        total = sum(m.file_size for m in members.values())
        print(group, len(ids), total, flush=True)
        print(
            sorted([(m.file_size, db) for db, m in members.items()], reverse=True)[:8], flush=True
        )
        check_space(total)
        for db, member in members.items():
            if Path(db).name != db or db in {"", ".", ".."}:
                raise ValueError("unexpected db_id")
            result[db] = save_sqlite(archive, member, DATABASES / (db + ".sqlite"))
        archive.close()
    meta["databases"] = result
    check_space(500000)
    (LOG / (group + ".extracted.json")).write_text(json.dumps(meta, indent=2) + "\n")
    raw.unlink()
    print("verified and removed", raw, "files", len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["spider_data", "bird_dev", "bird_train"])
    extract(parser.parse_args().group)

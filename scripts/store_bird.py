"""Stream verified BIRD SQLite bytes into one read-only SquashFS under the 30 GB cap."""

import hashlib
import io
import json
import os
import resource
import subprocess
import tarfile
import zipfile
from pathlib import Path

from extract_m1 import inventory
from receive_data import LOG, RAW, ROOT, check_space, digest

OUT = ROOT / "data/processed"
VIEW = OUT / "train_databases"
IMAGE = OUT / "train_databases.sqfs"
AUDIT = LOG / "bird_train.extracted.json"
MAX_IMAGE_BYTES = 13_000_000_000


def cap_image():
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_IMAGE_BYTES, MAX_IMAGE_BYTES))


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()
        self.size = 0

    def read(self, n):
        chunk = self.stream.read(n)
        if not self.size and not chunk.startswith(b"SQLite format 3\x00"):
            raise ValueError("Invalid SQLite file")
        self.sha.update(chunk)
        self.size += len(chunk)
        return chunk


def unzip(raw, meta):
    ids, prefix, nested = inventory("bird_train")
    # No uncompressed database or second zip is written to disk.
    data = io.BytesIO()
    with zipfile.ZipFile(raw) as outer, outer.open(nested) as src:
        for chunk in iter(lambda: src.read(4 * 1024**2), b""):
            data.write(chunk)
    meta["inner_sha256"] = hashlib.sha256(data.getbuffer()).hexdigest()
    archive = zipfile.ZipFile(data)
    members = {}
    for db in sorted(ids):
        if Path(db).name != db or db in {"", ".", ".."}:
            raise ValueError("invalid db")
        members[db] = archive.getinfo(f"{prefix}{db}/{db}.sqlite")
    if len(members) != 69:
        raise ValueError("invalid inventory")
    meta["sqlite_bytes"] = sum(m.file_size for m in members.values())
    print("raw SQLite bytes", meta["sqlite_bytes"], "DBs", len(members), flush=True)
    return archive, members


def pack(archive, members, meta):
    check_space(MAX_IMAGE_BYTES)
    part = IMAGE.with_suffix(".sqfs.part")
    if part.exists() or IMAGE.exists() or AUDIT.exists():
        raise FileExistsError("BIRD image or audit already exists")
    cmd = [
        "mksquashfs",
        "-",
        str(part),
        "-tar",
        "-comp",
        "zstd",
        "-Xcompression-level",
        "9",
        "-b",
        "256K",
        "-processors",
        "4",
        "-mem",
        "512M",
        "-noappend",
        "-no-progress",
        "-no-xattrs",
        "-mkfs-time",
        "0",
    ]
    meta["packing"] = cmd
    entries = meta["databases"] = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, preexec_fn=cap_image) as proc:
        try:
            with tarfile.open(mode="w|", fileobj=proc.stdin, bufsize=2**20) as out:
                for i, (db, member) in enumerate(members.items()):
                    if i % 5 == 0:
                        check_space(
                            max(0, MAX_IMAGE_BYTES - part.stat().st_size)
                            if part.exists()
                            else MAX_IMAGE_BYTES
                        )
                    info = tarfile.TarInfo(name=f"{db}.sqlite")
                    info.uid, info.gid, info.mode = os.getuid(), os.getgid(), 0o400
                    info.size = member.file_size
                    with archive.open(member) as src:
                        reader = HashReader(src)
                        out.addfile(info, reader)
                    if reader.size != member.file_size:
                        raise OSError("SQLite length mismatch")
                    entries[db] = {
                        "file": info.name,
                        "member": member.filename,
                        "size": info.size,
                        "sha256": reader.sha.hexdigest(),
                    }
                    print(f"packed {i + 1}/{len(members)}", db, info.size, flush=True)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("mksquashfs failed")
    check_space(1000000)
    meta["image"] = {"sha256": digest(part), "size": part.stat().st_size, "file": IMAGE.name}
    part.chmod(0o400)
    part.replace(IMAGE)
    AUDIT.with_suffix(".pending").write_text(json.dumps(meta, indent=2) + "\n")


def verify():
    pending = AUDIT.with_suffix(".pending")
    meta = json.loads(pending.read_text())
    if digest(IMAGE) != meta["image"]["sha256"]:
        raise ValueError("image SHA mismatch")
    subprocess.run(["bash", "scripts/mount_bird.sh", "mount"], cwd=ROOT, check=True)
    for i, (db, item) in enumerate(meta["databases"].items()):
        path = VIEW / item["file"]
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"database SHA mismatch {db}")
        if i % 10 == 0:
            print("verified", i + 1, flush=True)
    check_space(4096)
    pending.replace(AUDIT)
    print("All logical SQLite hashes matched:", len(meta["databases"]), meta["image"], flush=True)


def main():
    if not AUDIT.with_suffix(".pending").exists():
        raw = RAW / "bird_train.zip"
        meta = json.loads((LOG / "bird_train.zip.json").read_text())
        check_space(1000000)
        if IMAGE.exists() or IMAGE.with_suffix(".sqfs.part").exists() or AUDIT.exists():
            raise FileExistsError("refusing to overwrite an existing database image")
        if digest(raw) != meta["sha256"]:
            raise ValueError("outer archive SHA mismatch")
        print("outer hash matched, decoding inner archive in memory", flush=True)
        archive, members = unzip(raw, meta)
        # SHA-256 and OSS CRC64 of source verified, inner zip CRC checked and decoded into RAM.
        raw.unlink()
        print("removed", raw, flush=True)
        with archive:
            pack(archive, members, meta)
    verify()


if __name__ == "__main__":
    main()

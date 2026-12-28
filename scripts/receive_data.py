"""Receive a single public dataset file from stdin on paired. Verify before use."""

import argparse
import ctypes
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/downloads"
LOG = ROOT / "artifacts/m1/data"
LIMIT = 30_000_000_000
RESERVE = 150_000_000


def check_space(needed):
    subprocess.run(["df", "-h", "/data"], check=True, stdout=sys.stderr)
    used = int(subprocess.check_output(["du", "-sxB1", ROOT]).split()[0])
    free = shutil.disk_usage("/data").free
    print(f"used={used} free={free} requested={needed}", file=sys.stderr, flush=True)
    if used + needed + RESERVE >= LIMIT or free < needed + 2_000_000_000:
        raise RuntimeError("insufficient project budget or free space")


def digest(path):
    with path.open("rb") as inp:
        h = hashlib.sha256()
        for block in iter(lambda: inp.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("size", type=int)
    parser.add_argument("url")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--meta")
    parser.add_argument("--crc64", type=int)
    args = parser.parse_args()
    if Path(args.name).name != args.name or not args.name:
        raise ValueError("bad filename")
    dst = RAW / args.name
    part = RAW / (args.name + ".part")
    if dst.exists() or (part.stat().st_size if part.exists() else 0) != args.offset:
        raise ValueError("destination or offset mismatch")
    if not 0 <= args.offset <= args.size:
        raise ValueError("bad offset")
    check_space(args.size - args.offset)
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {args.size}\0".encode())
    crc64 = ctypes.CDLL("liblzma.so.5").lzma_crc64
    crc64.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
    crc64.restype = ctypes.c_uint64
    crc = 0

    def update(b):
        nonlocal crc
        sha.update(b)
        blob.update(b)
        if args.crc64 is not None:
            crc = crc64(b, len(b), crc)

    if args.offset:
        with part.open("rb") as inp:
            for block in iter(lambda: inp.read(4 * 1024**2), b""):
                update(block)
    checkpoint = args.offset
    with part.open("ab") as out:
        while block := sys.stdin.buffer.read(2 * 1024**2):
            if out.tell() + len(block) > args.size:
                raise ValueError("oversized response")
            if out.tell() - checkpoint >= 512 * 1024**2:
                checkpoint = out.tell()
                check_space(args.size - checkpoint)
                print(args.name, checkpoint, args.size, flush=True)
            update(block)
            out.write(block)
    if part.stat().st_size != args.size:
        raise ValueError(f"incomplete {part.stat().st_size}/{args.size}")
    if args.crc64 is not None and crc != args.crc64:
        raise ValueError(f"OSS CRC64 mismatch: {crc}")
    receipt = {
        "url": args.url,
        "size": args.size,
        "sha256": sha.hexdigest(),
        "crc64": args.crc64,
        "git_blob": blob.hexdigest(),
    }
    if args.meta:
        meta = json.loads((LOG / args.meta).read_text())
        if f"/{meta['id']}/resolve/{meta['sha']}/" not in args.url:
            raise ValueError("revision mismatch")
        (row,) = [x for x in meta["siblings"] if args.url.endswith("/" + x["rfilename"])]
        if row["size"] != args.size:
            raise ValueError("upstream size mismatch")
        if "lfs" in row:
            if row["lfs"]["sha256"] != sha.hexdigest():
                raise ValueError("upstream LFS hash mismatch")
        elif row["blobId"] != blob.hexdigest():
            raise ValueError("upstream Git hash mismatch")
        receipt.update({"revision": meta["sha"], "upstream": row})
    if digest(part) != sha.hexdigest():
        raise ValueError("disk SHA-256 mismatch")
    check_space(4096)
    part.replace(dst)
    (LOG / (args.name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print(args.name, args.size, sha.hexdigest(), flush=True)


if __name__ == "__main__":
    main()

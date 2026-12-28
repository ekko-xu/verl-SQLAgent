"""Publish a verified, self-contained run snapshot on the site persistent mount."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from verl_sqlagent.m1.runtime import ROOT, sha

PERSIST = Path("/srv/example/datasets/verl-SQLAgent-persist")
ADAPTER = {"adapter_model.safetensors", "adapter_model.bin"}
BINARY = {".bin", ".safetensors", ".pt", ".pth", ".pkl", ".ckpt", ".distcp"}


def include(path):
    if path.is_symlink() or not path.is_file() or path.name.startswith("."):
        return False
    if path.name in ADAPTER:
        if path.stat().st_size > 480 * 2**20 or not (path.parent / "adapter_config.json").is_file():
            raise ValueError(f"not a lightweight adapter: {path.name}")
        return True
    if path.suffix in BINARY or path.suffix in {".tmp", ".part", ".lock"}:
        return False
    if path.suffix in {".sqlite", ".parquet"} and not path.name.startswith(("mini.", "mock_")):
        return False
    return "optimizer" not in path.name.lower()


def copy_prefix(src, target, previous):
    """Freeze the size first so an appending log cannot outgrow the snapshot."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin:
        size = os.fstat(fin.fileno()).st_size
        if previous and previous.is_file() and previous.stat().st_size == size:
            if sha(previous) == sha(src):
                try:
                    os.link(previous, target)
                    return
                except OSError:
                    pass
        with target.open("xb") as fout:
            while size:
                data = fin.read(min(size, 4 * 2**20))
                if not data:
                    raise RuntimeError(f"log truncated during copy: {src}")
                fout.write(data)
                size -= len(data)
            fout.flush()
            os.fsync(fout.fileno())


def sources(root):
    for folder, dest in (("artifacts", "artifacts"), (".machine/logs", "logs")):
        directory = root / folder
        for item in sorted(directory.rglob("*")):
            if include(item) and item.resolve() == item:
                yield item, Path(dest) / item.relative_to(directory)
    for name in ["splits_manifest.json", "splits_manifest.sha256", "exports.json"]:
        yield root / "data/processed" / name, Path("data/processed") / name
    # Keep Ray driver/worker evidence, excluding sockets, symlinks and runtime config.
    ray = root / ".runtime/r"
    for session in sorted(ray.glob("session_20*")):
        logs = session / "logs"
        for item in sorted(logs.rglob("*")):
            if item.suffix not in {".log", ".err", ".out", ".jsonl"}:
                continue
            if item.resolve() == item and include(item):
                yield item, Path("logs/ray") / session.name / item.relative_to(logs)
    host = root / ".runtime/triton-host.jsonl"
    if host.is_file():
        yield host, Path("logs/triton-host.jsonl")


def _publish(root, persist, label):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain") or git("rev-parse", "main") != commit:
        raise RuntimeError("commit all project sources before backup")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"{stamp}-{label}-{uuid.uuid4().hex[:8]}"
    snapshots = persist / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    latest = persist / "latest"
    previous = latest.resolve(strict=True) if latest.is_symlink() else None
    if previous and previous.parent != snapshots:
        raise ValueError("unexpected snapshot link")
    files = list(sources(root))
    if shutil.disk_usage(persist).free < sum(x.stat().st_size for x, _ in files) + 2**30:
        raise RuntimeError("persistent storage full")
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=snapshots) as work:
        # Rename only the child. TemporaryDirectory owns the empty envelope.
        tmp = Path(work) / name
        tmp.mkdir()
        git("bundle", "create", str(tmp / "project.bundle"), "main")
        git("bundle", "verify", str(tmp / "project.bundle"))
        refs = git("bundle", "list-heads", str(tmp / "project.bundle"))
        if refs.split() != [commit, "refs/heads/main"]:
            raise RuntimeError("bundle commit changed")
        git("archive", "--format=tar.gz", "-o", str(tmp / "source.tar.gz"), commit)
        srcdir = tmp / "source"
        srcdir.mkdir()
        subprocess.run(
            ["tar", "--no-same-owner", "-xzf", tmp / "source.tar.gz", "-C", srcdir], check=True
        )
        (tmp / "commit").write_text(commit + "\n")
        for src, rel in files:
            copy_prefix(src, tmp / rel, previous / rel if previous else None)
        info = {"snapshot": name, "commit": commit, "label": label, "utc": stamp}
        (tmp / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")
        items = [p for p in sorted(tmp.rglob("*")) if p.is_file()]
        sums = tmp / "SHA256SUMS"
        sums.write_text("".join(f"{sha(p)}  {p.relative_to(tmp)}\n" for p in items))
        subprocess.run(["sha256sum", "--check", "--quiet", sums.name], cwd=tmp, check=True)
        for file in (sums, tmp / "project.bundle", tmp / "source.tar.gz", tmp / "receipt.json"):
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
        os.replace(tmp, snapshots / name)
    redirect = persist / f".latest-{name}"
    redirect.symlink_to(Path("snapshots") / name)
    os.replace(redirect, latest)
    info.update(files=len(items), sha256=sha(snapshots / name / "SHA256SUMS"))
    print("PERSIST", json.dumps(info), flush=True)
    return info


def snapshot(label, *, root=ROOT, persist=PERSIST):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", label):
        raise ValueError("invalid snapshot label")
    if persist == PERSIST and (
        persist.resolve() != persist or persist.parent.stat().st_dev == root.stat().st_dev
    ):
        raise ValueError("independent persistent mount required")
    subprocess.run(["df", "-h", root, persist.parent], check=True)
    persist.mkdir(mode=0o700, exist_ok=True)
    with (persist / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _publish(root, persist, label)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    snapshot(parser.parse_args().label)

import subprocess

import pytest

from verl_sqlagent.persist import snapshot


def test_verified_snapshot_is_atomic_and_skips_full_weights(tmp_path):
    root = tmp_path / "repo"
    store = tmp_path / "store"
    root.mkdir()

    def git(*args):
        return subprocess.run(["git", *args], check=True, cwd=root, capture_output=True)

    git("init", "-b", "main")
    (root / ".gitignore").write_text("artifacts/\ndata/\n.runtime/\n")
    git("add", ".gitignore")
    git("-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-m", "init")
    data = root / "data/processed"
    data.mkdir(parents=True)
    for path in ["splits_manifest.json", "splits_manifest.sha256", "exports.json"]:
        (data / path).write_text("test")
    ckpt = root / "artifacts/arm2/step20"
    ckpt.mkdir(parents=True)
    for path in ["adapter_model.safetensors", "adapter_config.json", "optim.pt", "model.bin"]:
        (ckpt / path).write_text("fixture")
    log = root / "artifacts/train.jsonl"
    log.write_text("20\n")
    ray = root / ".runtime/r/session_2026-test/logs"
    ray.mkdir(parents=True)
    (ray / "worker.err").write_text("failure")
    (ray / "private.json").write_text("excluded")
    first = snapshot("step20", root=root, persist=store)
    before = (store / "latest").resolve()
    assert before.name == first["snapshot"]
    assert (before / "logs/ray/session_2026-test/worker.err").read_text() == "failure"
    assert not (before / "logs/ray/session_2026-test/private.json").exists()
    assert (before / "source/.gitignore").read_bytes() == (root / ".gitignore").read_bytes()
    assert (before / "artifacts/arm2/step20/adapter_model.safetensors").read_text() == "fixture"
    assert not list(before.rglob("optim.pt"))
    assert not list(before.rglob("model.bin"))
    log.write_text("20\n40\n")
    (root / "uncommitted").touch()
    with pytest.raises(RuntimeError, match="commit"):
        snapshot("step40", root=root, persist=store)
    assert before == (store / "latest").resolve()
    (root / "uncommitted").unlink()
    snapshot("step40", root=root, persist=store)
    assert before != (store / "latest").resolve()
    assert (store / "latest/artifacts/train.jsonl").read_text() == "20\n40\n"
    assert (before / "artifacts/train.jsonl").read_text() == "20\n"
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=before, check=True)

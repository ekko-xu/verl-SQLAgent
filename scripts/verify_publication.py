"""Check the published snapshot without accessing any external data or model."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Fail on missing, relocated, or modified public files."""
    files = json.loads((ROOT / "PUBLISH.json").read_text(encoding="utf-8"))["files"]
    if not files or "README.md" not in files:
        raise ValueError("Missing publication manifest entries")
    for name, meta in files.items():
        target = ROOT / name
        if not target.resolve().is_relative_to(ROOT) or target.is_symlink():
            raise ValueError(f"Unexpected location for {name}")
        blob = target.read_bytes()
        if len(blob) != meta["bytes"] or hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise ValueError(f"Publication checksum mismatch for {name}")
    print(f"OK: {len(files)} published files")


if __name__ == "__main__":
    main()

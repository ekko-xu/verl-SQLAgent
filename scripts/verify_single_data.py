"""Publish the complete mirrored freeze after validating the project pins."""

import json
import time

from verl_sqlagent.data.frozen_copy import verified_copy
from verl_sqlagent.m1 import runtime


def main():
    if not runtime.SINGLE or runtime.ROOT != runtime.single.SITE:
        raise RuntimeError("only the assigned local copy")
    runtime.check_space()
    data = runtime.ROOT / "data"
    receipt = verified_copy(
        data / "processed", data / "staging-m1", runtime.ROOT / "configs/tools_sqlite.yaml"
    )
    receipt.update(commit=runtime.git(), verified_at=time.time())
    out = runtime.OUT / "single_data.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(out)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()

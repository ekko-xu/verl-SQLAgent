"""Scaled-v2 frozen greedy evaluation, followed by the time-gated K8 subset."""

import argparse
from pathlib import Path

from verl_sqlagent.scaled.evaluate import launch


def main():
    p = argparse.ArgumentParser(description=__doc__)

    def full(s):
        return Path(s).resolve(strict=True)

    p.add_argument("--train", type=full, required=True)
    p.add_argument("--after-greedy", type=full, help="Complete three-panel run, required for K8")
    p.add_argument("--resume", type=full)
    args = p.parse_args()
    launch(args.train, greedy=args.after_greedy, prior=args.resume)


if __name__ == "__main__":
    main()

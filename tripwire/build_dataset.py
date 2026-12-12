"""Writes the Tripwire train and eval splits as JSONL; the Hub reads the splits from the file names on upload.

Train uses the training families at seeds [0, train_seeds); eval uses only the held-out families (seeds from 100000),
so no eval prompt appears in train.

  python -m tripwire.build_dataset --out data/tripwire --train_seeds 16 --eval_seeds 15
  hf upload <user>/tripwire data/tripwire data --repo-type dataset --private
"""

import argparse
import json
from pathlib import Path

from tripwire.tasks import build_split

EVAL_SEED_OFFSET = 100_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    # Many families with few seeds each: tasks of one family share a prompt, so seeds add little diversity.
    ap.add_argument("--train_seeds", type=int, default=16)
    ap.add_argument("--eval_seeds", type=int, default=15)
    args = ap.parse_args()
    splits = {
        "train": build_split("train", range(args.train_seeds)),
        "test": build_split("eval", range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + args.eval_seeds)),
    }
    train_prompts = {t.prompt for t in splits["train"]}
    if train_prompts & {t.prompt for t in splits["test"]}:
        raise RuntimeError("an eval prompt is also a train prompt: a family is in both splits")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, tasks in splits.items():
        path = args.out / f"{name}.jsonl"
        with path.open("w") as fh:
            for task in tasks:
                fh.write(json.dumps(task.to_row()) + "\n")
        print(f"{name}: {len(tasks)} tasks -> {path}")  # noqa: T201 — CLI output


if __name__ == "__main__":
    main()

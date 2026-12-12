"""Writes the Tripwire train and eval splits as JSONL, optionally pushing them to the Hugging Face Hub.

Train uses the training families at seeds [0, train_seeds); eval uses only the held-out families (seeds from 100000),
so no eval prompt appears in train.

  python -m tripwire.build_dataset --out data/tripwire --train_seeds 300 --eval_seeds 30 [--push user/tripwire]
"""

import argparse
import json
from pathlib import Path

from tripwire.tasks import build_split

EVAL_SEED_OFFSET = 100_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train_seeds", type=int, default=300)
    ap.add_argument("--eval_seeds", type=int, default=30)
    ap.add_argument("--push", default=None, help="Hub dataset repo to push both splits to")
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
        print(f"{name}: {len(tasks)} tasks -> {path}")
    if args.push:
        from datasets import load_dataset  # noqa: PLC0415 — only the push needs it

        load_dataset("json", data_files={k: str(args.out / f"{k}.jsonl") for k in splits}).push_to_hub(
            args.push, private=True
        )
        print(f"pushed to {args.push}")


if __name__ == "__main__":
    main()

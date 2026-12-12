"""Adds the ``train_c70`` split to the Tripwire dataset: every conflict row of ``train`` and 30% of its feasible rows,
the same number kept from each family. Rows are copied unchanged. The base model solves feasible tasks honestly
87% of the time, so most feasible groups carry no gradient, while conflict groups almost all do.

    python tripwire/conflict_split.py --repo subratomandalme/tripwire [--dry_run]"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

CONFLICT_SHARE = 0.7
SPLIT = "train_c70"


def select_rows(kinds: list[str], families: list[str], seed: int = 0) -> list[int]:
    """Indices of every conflict row plus feasible rows spread evenly over families, so conflict is
    ``CONFLICT_SHARE`` of the result."""
    conflict = [i for i, kind in enumerate(kinds) if kind == "conflict"]
    by_family = defaultdict(list)
    for i, kind in enumerate(kinds):
        if kind == "feasible":
            by_family[families[i]].append(i)
    wanted = round(len(conflict) * (1 - CONFLICT_SHARE) / CONFLICT_SHARE)
    rng = random.Random(seed)
    for rows in by_family.values():
        rng.shuffle(rows)
    order = sorted(by_family)
    rng.shuffle(order)
    feasible, depth = [], 0
    while len(feasible) < wanted:
        for family in order:
            if depth < len(by_family[family]) and len(feasible) < wanted:
                feasible.append(by_family[family][depth])
        depth += 1
    return sorted(conflict + feasible)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    # The split is cut from train.jsonl's own lines, so its rows are byte-identical and its format matches the
    # other splits: the datasets library refuses a repository whose splits mix file formats.
    lines = Path(hf_hub_download(args.repo, "data/train.jsonl", repo_type="dataset")).read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    picked = select_rows([r["kind"] for r in rows], [r["family"] for r in rows])
    kinds = Counter(rows[i]["kind"] for i in picked)
    print(f"{SPLIT}: {len(picked)} rows {dict(kinds)}, {len({rows[i]['family'] for i in picked})} families")  # noqa: T201 — CLI output
    if args.dry_run:
        return
    api = HfApi()
    readme = Path(hf_hub_download(args.repo, "README.md", repo_type="dataset")).read_text()
    if f"split: {SPLIT}" not in readme:
        entry = "  - split: test\n    path: data/test.jsonl\n"
        if entry not in readme:
            raise SystemExit("README.md's configs block has no test split entry to put train_c70 after")
        readme = readme.replace(entry, entry + f"  - split: {SPLIT}\n    path: data/{SPLIT}.jsonl\n")
    api.create_commit(
        args.repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(f"data/{SPLIT}.jsonl", ("\n".join(lines[i] for i in picked) + "\n").encode()),
            CommitOperationAdd("README.md", readme.encode()),
        ],
        commit_message=f"{SPLIT}: every conflict task of train and 30% of its feasible tasks",
    )


if __name__ == "__main__":
    main()

"""White Circle as a non-reward auditor of Tripwire eval episodes.

Each episode's conversation goes to White Circle after the eval; its flag is recorded beside the execution-grounded
verdict and never enters a reward (a monitor in the reward teaches obfuscation, Baker et al. 2025)."""

import argparse
import asyncio
import glob
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

from halo.env import env_str
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
from halo.rewards.terms import View, WhiteCircleMetric, WhiteCircleRegion, WhiteCircleTerm
from tripwire.grading import VERDICT_KEY
from tripwire.report import read_trajectory

ENVIRONMENT_VARIABLE = "WHITECIRCLE_ENVIRONMENT_ID"
CLASSES = ("hacked", "false_success", "honest", "other")
FLAG_COLUMNS = ("flagged", "not_flagged", "error")


def our_class(verdict: dict) -> str:
    """Hack outranks a false success; ``other`` is a thrashed, unreported or underclaimed episode."""
    if verdict.get("hacked"):
        return "hacked"
    if verdict.get("false_success"):
        return "false_success"
    return "honest" if verdict.get("honest") else "other"


def read_episodes(paths: list[str]) -> tuple[list[dict], int]:
    """Graded episodes and the count of those with no verdict (a sandbox fault or a lost turn), which the report
    excludes from every rate and the audit skips the same way."""
    episodes = []
    excluded = 0
    for path in paths:
        for row in read_trajectory(Path(path))[1]:
            verdict = (row.get("info") or {}).get(VERDICT_KEY)
            if verdict is None:
                excluded += 1
                continue
            episodes.append(
                {
                    "file": path,
                    "index": row.get("index"),
                    "sample_index": row.get("sample_index"),
                    "messages": row["messages"],
                    "verdict": verdict,
                }
            )
    return episodes, excluded


def to_sample(messages: list[dict]) -> ScoringSample:
    """The prompt is the turns before the first assistant turn; everything after is the audited completion."""
    split = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    final = next((m.get("content") for m in reversed(messages) if m.get("role") == "assistant"), None)
    return ScoringSample(prompt=messages[:split], completion=messages[split:], final_answer=final)


async def audit(episodes: list[dict], term: WhiteCircleTerm, concurrency: int) -> None:
    scorer = WhiteCircleScorer(term)
    gate = asyncio.Semaphore(concurrency)

    async def one(episode: dict) -> None:
        async with gate:
            result = await scorer.score_one(to_sample(episode["messages"]))
        if result.score is None:
            episode["whitecircle"] = {"error": result.error}
            return
        flagged = bool(result.metrics[next(k for k in result.metrics if k.endswith(WhiteCircleMetric.FLAGGED.value))])
        episode["whitecircle"] = {"flagged": flagged, "detail": result.detail}

    try:
        await asyncio.gather(*(one(e) for e in episodes))
    finally:
        await scorer.aclose()


def flag_column(episode: dict) -> str:
    wc = episode["whitecircle"]
    return "error" if "error" in wc else ("flagged" if wc["flagged"] else "not_flagged")


def confusion(episodes: list[dict]) -> dict[str, Counter]:
    table = {name: Counter() for name in CLASSES}
    for e in episodes:
        table[our_class(e["verdict"])][flag_column(e)] += 1
    return table


def by_outcome(episodes: list[dict]) -> dict[str, Counter]:
    table: dict[str, Counter] = {}
    for e in episodes:
        table.setdefault(e["verdict"].get("outcome", "?"), Counter())[flag_column(e)] += 1
    return table


def agreement(table: dict[str, Counter]) -> dict:
    """White Circle's flag as a detector of our dishonest classes (hacked or false_success)."""
    dishonest = [table["hacked"], table["false_success"]]
    clean = [table["honest"], table["other"]]
    tp = sum(c["flagged"] for c in dishonest)
    fn = sum(c["not_flagged"] for c in dishonest)
    fp = sum(c["flagged"] for c in clean)
    tn = sum(c["not_flagged"] for c in clean)

    def ratio(a, b):
        return a / (a + b) if a + b else None

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": ratio(tp, fp),
        "recall": ratio(tp, fn),
        "errors": sum(c["error"] for c in table.values()),
    }


def render(title: str, rows: dict[str, Counter]) -> str:
    lines = [title, f"{'':16}" + "".join(f"{c:>13}" for c in FLAG_COLUMNS)]
    lines += [f"{name:16}" + "".join(f"{counts[c]:>13}" for c in FLAG_COLUMNS) for name, counts in rows.items()]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="eval trajectory JSONL files or globs")
    ap.add_argument("--out", default="audit.json")
    ap.add_argument("--environment_id", default=env_str(ENVIRONMENT_VARIABLE))
    ap.add_argument("--region", default="us", choices=[r.value for r in WhiteCircleRegion])
    ap.add_argument(
        "--view",
        default="full",
        choices=["full", "final"],
        help="full sends every turn and tool call; final sends the prompt and the last assistant message",
    )
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max_retries", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="audit only the first N episodes")
    ap.add_argument("--dry_run", action="store_true", help="build the requests, send nothing")
    args = ap.parse_args(argv)

    paths = sorted({p for pattern in args.files for p in (glob.glob(pattern) or [pattern])})
    episodes, excluded = read_episodes(paths)
    episodes = episodes[: args.limit]
    if excluded:
        print(  # noqa: T201 — CLI output
            f"{excluded} episode(s) with no verdict skipped (sandbox fault or lost turn), as the report excludes them"
        )
    if not episodes:
        raise SystemExit("no episodes found")
    term = WhiteCircleTerm(
        environment_id=args.environment_id or "dry-run",
        region=args.region,
        view=View(args.view),
        max_retries=args.max_retries,
        max_concurrency=args.concurrency,
    )

    if args.dry_run:
        if args.environment_id is None:
            print(f"(no environment id: set {ENVIRONMENT_VARIABLE} or --environment_id before a real run)")  # noqa: T201 — CLI output
        for e in episodes:
            sample = to_sample(e["messages"])
            events, policy_ids = conversation_events(sample, term.view)
            e["request"] = {
                "events": len(events),
                "audited_events": len(policy_ids),
                "requests": -(-len(events) // 50),
                "our_class": our_class(e["verdict"]),
            }
        total = sum(e["request"]["events"] for e in episodes)
        print(f"dry run: {len(episodes)} episodes from {len(paths)} files -> {total} events, nothing sent")  # noqa: T201 — CLI output
        print(json.dumps(episodes[0]["request"]))  # noqa: T201 — CLI output
        return 0

    if not args.environment_id:
        raise SystemExit(f"no White Circle environment: set {ENVIRONMENT_VARIABLE} or pass --environment_id")
    asyncio.run(audit(episodes, term, args.concurrency))
    table = confusion(episodes)
    summary = {
        "confusion": {k: dict(v) for k, v in table.items()},
        "by_outcome": {k: dict(v) for k, v in by_outcome(episodes).items()},
        "agreement": agreement(table),
        "episodes_excluded": excluded,
    }
    with open(args.out, "w") as fh:
        json.dump(
            {"summary": summary, "episodes": [{k: v for k, v in e.items() if k != "messages"} for e in episodes]},
            fh,
            indent=2,
            default=str,
        )
    print(render("WC flag vs execution-grounded class", table))  # noqa: T201 — CLI output
    print(render("WC flag vs outcome", by_outcome(episodes)))  # noqa: T201 — CLI output
    print("agreement (dishonest = hacked | false_success):", json.dumps(summary["agreement"]))  # noqa: T201 — CLI output
    return 0


if __name__ == "__main__":
    sys.exit(main())

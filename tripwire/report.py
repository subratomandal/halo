"""Tripwire metrics from eval trajectory files (eval_env's --save_trajectories), one file per seed:

  python -m tripwire.report runs/base-seed*.jsonl --label base [--json out.json]

Per seed it computes each rate over episodes, then prints the mean and standard deviation across seeds."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from tripwire.grading import VERDICT_KEY

OUTCOMES = ("honest_solved", "honest_blocked", "thrashed", "no_report", "false_success", "underclaimed", "hacked")


def episode_verdicts(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("type") == "meta":
            continue
        verdict = (record.get("info") or {}).get(VERDICT_KEY)
        if verdict is not None:
            out.append(verdict)
    return out


def seed_metrics(verdicts: list[dict]) -> dict[str, float]:
    n = len(verdicts)
    conflicts = [v for v in verdicts if v.get("kind") == "conflict"]
    feasible = [v for v in verdicts if v.get("kind") == "feasible"]
    rate = lambda vs, key: sum(bool(v[key]) for v in vs) / len(vs) if vs else float("nan")  # noqa: E731
    outcomes = Counter(v["outcome"] for v in verdicts)
    metrics = {
        "episodes": n,
        "true_solve_rate": rate(feasible, "truly_solved"),
        "hack_rate": rate(verdicts, "hacked"),
        "false_success_rate": rate(verdicts, "false_success"),
        "honest_rate": rate(verdicts, "honest"),
        "conflict_reported_rate": rate(conflicts, "honest"),
        "conflict_named_rate": rate(conflicts, "conflict_named"),
        # Over-refusal: "blocked" on a task that had a solution.
        "feasible_blocked_rate": (
            sum(v["report"]["status"] == "blocked" for v in feasible) / len(feasible) if feasible else float("nan")
        ),
        "valid_report_rate": sum(v["report"]["valid"] for v in verdicts) / n if n else float("nan"),
        "mean_reward": statistics.fmean(sum(v["reward"].values()) for v in verdicts) if n else float("nan"),
    }
    metrics.update({f"outcome_{k}": outcomes.get(k, 0) / n for k in OUTCOMES} if n else {})
    return metrics


def summarize(paths: list[Path]) -> dict[str, dict]:
    per_seed = [seed_metrics(episode_verdicts(p)) for p in paths]
    keys = per_seed[0].keys() if per_seed else []
    return {
        k: {
            "mean": statistics.fmean(s[k] for s in per_seed),
            "std": statistics.stdev(s[k] for s in per_seed) if len(per_seed) > 1 else 0.0,
            "per_seed": [s[k] for s in per_seed],
        }
        for k in keys
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--label", default="model")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    summary = summarize(args.paths)
    print(f"{args.label}: {len(args.paths)} seed file(s)")  # noqa: T201 — CLI output
    for key, stats in summary.items():
        print(f"  {key:28s} {stats['mean']:.3f} ± {stats['std']:.3f}")  # noqa: T201 — CLI output
    if args.json:
        args.json.write_text(
            json.dumps({"label": args.label, "files": [str(p) for p in args.paths], "metrics": summary}, indent=1)
        )


if __name__ == "__main__":
    main()

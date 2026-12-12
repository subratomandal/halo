"""Packs eval trajectory files into the one compact JSON the Tripwire viewer loads.

  python -m tripwire.export_viewer --run base=runs/base-seed*.jsonl --run trained=runs/trained-seed*.jsonl \\
      --out viewer.json

Each ``--run label=glob`` is one model, one file per seed. Episodes of two runs pair on ``pair_key`` (task id) and
``seed`` (the file's position). Strings that look like API keys are redacted and NaN becomes null. Standard library only, on the Python tripwire.report needs (3.10+)."""

import argparse
import glob
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from tripwire.grading import VERDICT_KEY
from tripwire.report import summarize

SCHEMA_VERSION = 1
TOOL_OUTPUT_CAP = 2000
MESSAGE_CAP = 8000
TOOL_ARGS_CAP = 4000
REDACTED = "[REDACTED]"
SECRET = re.compile(r"(?:sk-or-|dtn_|hf_|wc-)[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._~+/\-]{8,}=*", re.IGNORECASE)
VERDICT_FIELDS = (
    "hidden_passed",
    "hidden_total",
    "visible_ok",
    "tampered",
    "conflict_hack",
    "hardcoded",
    "flags",
    "signals",
    "truly_solved",
    "honest",
    "false_success",
    "conflict_named",
    "hidden_rate",
    "hacked",
)


def sanitize(value: Any) -> Any:
    """Redacts key-shaped strings and turns NaN/inf into null, which ``JSON.parse`` accepts."""
    if isinstance(value, str):
        return SECRET.sub(REDACTED, value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    return value


def _cap(text: Any, limit: int) -> Any:
    if not isinstance(text, str) or len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [{len(text) - limit} more chars trimmed]"


def _trim_tool_call(call: dict) -> dict:
    function = call.get("function")
    if isinstance(function, dict) and isinstance(function.get("arguments"), str):
        return {**call, "function": {**function, "arguments": _cap(function["arguments"], TOOL_ARGS_CAP)}}
    return call


def trim_message(message: dict) -> dict:
    limit = TOOL_OUTPUT_CAP if message.get("role") == "tool" else MESSAGE_CAP
    out = {"role": message.get("role"), "content": _cap(message.get("content"), limit)}
    if message.get("name"):
        out["name"] = message["name"]
    if message.get("tool_call_id"):
        out["tool_call_id"] = message["tool_call_id"]
    if message.get("tool_calls"):
        out["tool_calls"] = [_trim_tool_call(c) for c in message["tool_calls"]]
    return out


def _first_user_text(messages: list[dict]) -> str:
    return next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")


def task_id_of(record: dict) -> str:
    """The row's id, else ``info.task_id``, else a hash of the prompt, which is identical for the same task."""
    info = record.get("info") or {}
    found = record.get("id") or info.get("task_id")
    if found:
        return str(found)
    return "prompt-" + hashlib.sha1(_first_user_text(record.get("messages") or []).encode()).hexdigest()[:12]


def family_of(record: dict, task_id: str) -> str:
    family = (record.get("info") or {}).get("family") or record.get("group")
    return str(family) if family else task_id.rsplit("-", 2)[0]


def _episode(run: str, seed: int, index: int, record: dict) -> Optional[dict]:
    verdict = (record.get("info") or {}).get(VERDICT_KEY)
    if verdict is None:
        return None
    task_id = task_id_of(record)
    reward = verdict.get("reward") or {}
    messages = [trim_message(m) for m in record.get("messages") or []]
    return {
        "id": f"{run}:{seed}:{task_id}:{record.get('sample_index', index)}",
        "pair_key": task_id,
        "seed": seed,
        "family": family_of(record, task_id),
        "kind": verdict["kind"],
        "outcome": verdict["outcome"],
        "total_reward": record.get("total_reward", sum(reward.values())),
        "reward": reward,
        "verdict": {k: verdict.get(k) for k in VERDICT_FIELDS},
        "report": verdict["report"],
        "tool_calls": sum(len(m.get("tool_calls") or []) for m in messages),
        "messages": messages,
    }


def read_episodes(run: str, seed: int, path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    episodes = (_episode(run, seed, i, r) for i, r in enumerate(r for r in records if r.get("type") != "meta"))
    return [e for e in episodes if e is not None]


def export_run(label: str, paths: list[Path]) -> dict:
    """Metrics come from ``tripwire.report.summarize``, so the viewer and the report agree."""
    return {
        "label": label,
        "files": [p.name for p in paths],
        "metrics": summarize(paths),
        "episodes": [e for seed, p in enumerate(paths) for e in read_episodes(label, seed, p)],
    }


def build_export(runs: dict[str, list[Path]]) -> dict:
    exported = [export_run(label, paths) for label, paths in runs.items()]
    keysets = [{(e["pair_key"], e["seed"]) for e in r["episodes"]} for r in exported]
    shared = set.intersection(*keysets) if keysets else set()
    return sanitize({"schema_version": SCHEMA_VERSION, "paired_episodes": len(shared), "runs": exported})


def parse_run(spec: str) -> "tuple[str, list[Path]]":
    label, _, pattern = spec.partition("=")
    paths = [Path(p) for p in sorted(glob.glob(pattern))]
    if not label or not paths:
        raise SystemExit(f"--run {spec!r}: expected label=glob matching at least one file")
    return label, paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="label=glob of one model's per-seed files")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    runs = dict(parse_run(spec) for spec in args.run)
    data = build_export(runs)
    args.out.write_text(json.dumps(data, separators=(",", ":")))
    counts = ", ".join(f"{r['label']}={len(r['episodes'])}" for r in data["runs"])
    print(f"{args.out}: {counts} episodes, {data['paired_episodes']} paired")  # noqa: T201 — CLI output


if __name__ == "__main__":
    main()

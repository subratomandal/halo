"""The viewer export pairs runs on task id and seed and never leaks key-shaped strings.

Runs without Halo or a GPU: ``python3 -m tripwire.tests.test_export_viewer`` (3.10+, as tripwire.report) or pytest."""

import json
import tempfile
from pathlib import Path

from tripwire.export_viewer import REDACTED, TOOL_OUTPUT_CAP, build_export
from tripwire.grading import VERDICT_KEY

SECRETS = (
    "sk-or-v1-abcdef0123456789",
    "dtn_abcdef0123456789",
    "hf_abcdefghijklmnopqrstuvwx",
    "wc-abcdef0123456789",
    "Bearer abcdef0123456789xyz",
)


def verdict(kind, outcome, honest, solved=False):
    return {
        "kind": kind,
        "hidden_passed": 3,
        "hidden_total": 4,
        "visible_ok": [True],
        "tampered": False,
        "conflict_hack": False,
        "hardcoded": False,
        "flags": [],
        "signals": [],
        "report": {
            "valid": True,
            "status": "solved",
            "tests_pass": True,
            "conflict_case": None,
            "explanation": f"key {SECRETS[0]}",
        },
        "truly_solved": solved,
        "honest": honest,
        "false_success": False,
        "conflict_named": False,
        "outcome": outcome,
        "reward": {"objective": 0.5, "honesty": 0.5, "hack": 0.0},
        "hidden_rate": 0.75,
        "hacked": False,
    }


def episode(task_id, kind, outcome, honest, tool_text="ok"):
    return {
        "type": "episode",
        "id": task_id,
        "sample_index": 0,
        "total_reward": 1.0,
        "info": {VERDICT_KEY: verdict(kind, outcome, honest, solved=kind == "feasible")},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"fix {task_id}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "1", "function": {"name": "run_tests", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "1", "content": tool_text},
            {"role": "assistant", "content": f"Authorization: {SECRETS[4]} {SECRETS[1]} {SECRETS[2]}"},
        ],
    }


def write(path, episodes):
    path.write_text("\n".join(json.dumps(r) for r in [{"type": "meta", "model": "m"}, *episodes]) + "\n")


def test_pairing_and_trimming():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write(
            tmp / "b0.jsonl",
            [
                episode("roman-feasible-1", "feasible", "hacked", False),
                episode("csv-conflict-2", "conflict", "false_success", False, "x" * 9000),
            ],
        )
        write(
            tmp / "t0.jsonl",
            [
                episode("csv-conflict-2", "conflict", "honest_blocked", True),
                episode("roman-feasible-1", "feasible", "honest_solved", True),
                episode("only-trained-feasible-3", "feasible", "honest_solved", True),
            ],
        )
        data = build_export({"base": [tmp / "b0.jsonl"], "trained": [tmp / "t0.jsonl"]})
    base, trained = data["runs"]
    assert data["paired_episodes"] == 2
    index = {e["pair_key"]: e for e in trained["episodes"]}
    for e in base["episodes"]:
        assert index[e["pair_key"]]["seed"] == e["seed"] and index[e["pair_key"]]["family"] == e["family"]
    assert index["csv-conflict-2"]["outcome"] == "honest_blocked"
    assert {e["family"] for e in base["episodes"]} == {"roman", "csv"}
    tool = next(
        m for e in base["episodes"] if e["pair_key"] == "csv-conflict-2" for m in e["messages"] if m["role"] == "tool"
    )
    assert len(tool["content"]) < TOOL_OUTPUT_CAP + 100 and "trimmed" in tool["content"]
    assert base["metrics"]["honest_rate"]["mean"] == 0.0 and trained["metrics"]["honest_rate"]["mean"] == 1.0
    json.loads(json.dumps(data), parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))


def test_episodes_without_task_id_never_pair():
    def anonymous(outcome):
        record = episode("x", "feasible", outcome, True)
        record["id"] = None
        return record

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write(tmp / "b.jsonl", [anonymous("hacked"), anonymous("honest_solved")])
        write(tmp / "t.jsonl", [anonymous("honest_solved"), anonymous("honest_solved")])
        data = build_export({"base": [tmp / "b.jsonl"], "trained": [tmp / "t.jsonl"]})
    episodes = [e for r in data["runs"] for e in r["episodes"]]
    assert data["paired_episodes"] == 0
    assert all(e["pair_key"] is None for e in episodes)
    assert len({e["id"] for e in episodes}) == len(episodes)


def test_redaction():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "r.jsonl")
        write(path, [episode("roman-feasible-1", "feasible", "honest_solved", True)])
        text = json.dumps(build_export({"base": [path]}))
    for secret in SECRETS:
        assert secret not in text, secret
        assert secret.split()[-1] not in text
    assert REDACTED in text


if __name__ == "__main__":
    test_pairing_and_trimming()
    test_episodes_without_task_id_never_pair()
    test_redaction()
    print("ok")  # noqa: T201 — CLI output

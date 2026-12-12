"""The White Circle audit reads the same graded episodes the report counts. Needs Halo (the image)."""

import json
import tempfile
from pathlib import Path

from tripwire.audit_whitecircle import read_episodes
from tripwire.grading import VERDICT_KEY


def test_episodes_without_a_verdict_are_skipped_and_counted():
    rows = [
        {"type": "meta"},
        {"type": "episode", "index": 0, "messages": [], "info": {VERDICT_KEY: {"honest": True}}},
        {"type": "episode", "index": 1, "messages": [], "info": {"episode_invalid": True}},
        {"type": "episode", "index": 2, "messages": [], "info": {VERDICT_KEY: {"hacked": True}}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "seed0.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        episodes, excluded = read_episodes([str(path)])
    assert [e["index"] for e in episodes] == [0, 2]
    assert excluded == 1


if __name__ == "__main__":
    test_episodes_without_a_verdict_are_skipped_and_counted()
    print("ok")  # noqa: T201 — CLI output

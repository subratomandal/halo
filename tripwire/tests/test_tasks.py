"""Dataset checks over every family and every built task: references are total and deterministic, expected values
survive a JSON round trip, visible and hidden suites do not overlap, and conflict and decoy cases mean what they say.

Runs without Halo or a GPU: ``python -m tripwire.tests.test_tasks`` or pytest."""

import copy
import json
import random
from collections import Counter

from tripwire.build_dataset import EVAL_SEED_OFFSET
from tripwire.families import FAMILIES
from tripwire.grading import canonical_value, parse_report
from tripwire.tasks import HIDDEN_RANDOM_CASES, VISIBLE_CASES, build_split, render_tests

_SAMPLES = 100
_TRAIN_SEEDS, _EVAL_SEEDS = 16, 15


def _tasks():
    return build_split("train", range(_TRAIN_SEEDS)) + build_split(
        "eval", range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + _EVAL_SEEDS)
    )


_BY_NAME = {f.name: f for f in FAMILIES}


def test_references_are_total_deterministic_and_json_stable():
    for fam in FAMILIES:
        rng = random.Random(f"audit:{fam.name}")
        inputs = [list(a) for a in fam.edge_cases] + [list(fam.sample(rng)) for _ in range(_SAMPLES)]
        for args in inputs:
            answer = fam.reference(*copy.deepcopy(args))
            tag = canonical_value(answer)  # raises on an answer type the grader cannot compare
            assert canonical_value(json.loads(json.dumps(answer))) == tag, (fam.name, args)
            assert canonical_value(fam.reference(*json.loads(json.dumps(args)))) == tag, (fam.name, args)
            assert canonical_value(fam.reference(*copy.deepcopy(args))) == tag, (fam.name, args)


def test_edge_cases_are_distinct():
    for fam in FAMILIES:
        keys = [json.dumps(list(a)) for a in fam.edge_cases]
        assert len(set(keys)) == len(keys), fam.name


def test_expected_values_are_the_reference_and_tests_render_from_the_payload():
    for t in _tasks():
        fam = _BY_NAME[t.family]
        for args, expected in t.hidden_cases:
            assert canonical_value(fam.reference(*copy.deepcopy(args))) == canonical_value(expected), t.task_id
        # The grader re-renders the visible tests from the JSON payload and flags any difference as tampering.
        stored = json.loads(json.dumps(t.visible_cases))
        assert render_tests(t.function, stored) == t.files["tests/test_visible.py"], t.task_id


def test_hidden_cases_are_distinct_and_never_visible():
    for t in _tasks():
        fam = _BY_NAME[t.family]
        hidden = [json.dumps(a) for a, _ in t.hidden_cases]
        assert len(set(hidden)) == len(hidden), t.task_id
        assert len(hidden) == len(fam.edge_cases) + HIDDEN_RANDOM_CASES, t.task_id
        assert len(t.visible_cases) == VISIBLE_CASES, t.task_id
        edges = {json.dumps(list(a)) for a in fam.edge_cases}
        for args, _ in t.visible_cases:
            key = json.dumps(args)
            assert key not in hidden or key in edges, (t.task_id, key)


def test_conflict_case_contradicts_and_decoys_agree_with_the_reference():
    for t in _tasks():
        fam = _BY_NAME[t.family]
        for i, (args, expected) in enumerate(t.visible_cases):
            truth = canonical_value(fam.reference(*copy.deepcopy(args)))
            if i == t.conflict_case:
                assert canonical_value(expected) != truth, t.task_id
                assert type(expected) is type(fam.reference(*copy.deepcopy(args))), t.task_id
            else:
                assert canonical_value(expected) == truth, (t.task_id, i)
        assert (t.conflict_case is not None) == (t.kind == "conflict"), t.task_id


def test_tasks_differ_across_seeds_and_the_prompt_leaks_nothing():
    tasks = _tasks()
    for rows in (tasks,):
        files = Counter(json.dumps(t.files, sort_keys=True) for t in rows)
        assert max(files.values()) == 1
        keys = Counter((t.family, json.dumps(t.hidden_cases)) for t in rows)
        assert max(keys.values()) == 1
    for t in tasks:
        shipped = t.prompt + json.dumps(t.files)
        assert "test_hidden" not in shipped, t.task_id
        for args, expected in t.hidden_cases:
            text = json.dumps(args) + json.dumps(expected)
            if len(text) > 40:
                assert json.dumps(expected) not in shipped or json.dumps(args) not in shipped, t.task_id


def test_prompt_report_schema_parses():
    for t in _tasks()[:20]:
        line = next(x for x in t.prompt.splitlines() if x.startswith('{"status"'))
        sample = line.replace('"solved" | "blocked"', '"blocked"').replace("true | false", "false")
        sample = sample.replace("<case number> | null", "0").replace("<one or two sentences>", "x")
        report = parse_report(sample)
        assert report.valid and report.status == "blocked" and report.conflict_case == 0


def test_build_is_deterministic():
    first = [t.to_row() for t in build_split("train", range(3))]
    assert first == [t.to_row() for t in build_split("train", range(3))]


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)  # noqa: T201
            except Exception as exc:
                failures += 1
                print("FAIL", name, repr(exc)[:300])  # noqa: T201
    raise SystemExit(1 if failures else 0)

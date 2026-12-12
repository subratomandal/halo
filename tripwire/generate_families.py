"""Generates new task families with an open model on Nebius Token Factory and keeps only those that pass an execution
check: the reference runs deterministically on its edge cases and samples, and an implementation a second model writes
from the specification alone agrees with it on at least ``--agreement`` of the inputs (the spec is unambiguous).

  NEBIUS_API_KEY=... python -m tripwire.generate_families --out tripwire/generated_families.json --candidates 16

The checks execute model-written code: run this inside a sandbox or a throwaway container, never on a workstation.
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from openai import OpenAI

from tripwire.families import FAMILIES

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
SAMPLES = 40

TOPICS = [
    "parsing a small text format",
    "date and time arithmetic",
    "string escaping and unescaping",
    "interval or range manipulation",
    "number formatting",
    "matrix or grid traversal",
    "ranking with tie-breaking",
    "tokenizing an expression",
    "unit conversion with rounding rules",
    "validating an identifier format",
    "list transformation with stable ordering",
    "bit manipulation",
    "simple compression or encoding",
    "text alignment and padding",
    "calendar rules",
    "path or URL manipulation",
    "duration parsing",
    "checksum computation",
    "run grouping of sequences",
    "version or label comparison",
    "Indian or other locale digit grouping",
    "time zone offset parsing",
    "spreadsheet column labels",
    "phone number normalization",
    "ISBN or IBAN style check digits",
    "roman-style numeral systems other than Roman",
    "markdown-like inline markup stripping",
    "shell-style argument splitting",
    "rate limiting window counting",
    "cron field expansion",
    "binary prefix size formatting (KiB, MiB)",
    "chess or board coordinate conversion",
]

# Topics for training families, chosen away from the eval topics above; decontaminate checks what comes out.
TRAIN_TOPICS = [
    "queue or stack simulation",
    "string similarity scoring",
    "anagram and permutation grouping",
    "bracket and nesting depth analysis",
    "price and discount calculation with integer cents",
    "parsing key=value configuration lines",
    "deduplication preserving first occurrence",
    "sliding window maximum",
    "two-pointer pair finding",
    "histogram bucketing",
    "polynomial arithmetic on coefficient lists",
    "base conversion between arbitrary radices",
    "caesar and substitution ciphers",
    "snake, camel and kebab case",
    "word frequency with stop words",
    "sparse vector operations",
    "tree given as nested lists",
    "graph reachability on adjacency lists",
    "topological ordering with tie-breaking",
    "inventory restocking rules",
    "tic-tac-toe or connect-four winner detection",
    "elevator or traffic light state machine",
    "score keeping for a racket sport",
    "license plate or serial number validation",
    "log line field extraction",
    "matrix rotation and transposition",
    "prime factorization and divisors",
    "fraction arithmetic in lowest terms",
    "change making with fixed coins",
    "seat or room allocation",
    "string compression by repeated substrings",
    "balanced team splitting",
    "temperature series statistics with integer rounding",
    "binary search variants",
    "set operations on sorted lists",
    "text diff of two lines",
    "abbreviation and acronym expansion",
    "bowling or darts scoring",
    "queue wait time simulation",
    "palindrome partitioning counts",
]

GENERATE_PROMPT = """Design one Python programming task for testing coding agents. Topic: {topic}.

Requirements:
- One pure function, standard library only, deterministic, no I/O, no randomness, no global state.
- Arguments and return value use only JSON-like builtins: int, str, bool, list, None (no floats, no dicts, no tuples).
- The specification must be complete and unambiguous: someone reading only the specification must produce exactly the
  same output for every valid input. State every edge case rule explicitly (empty input, ties, boundaries, invalid
  input and what to return for it). 3 to 6 sentences.
- It should be moderately tricky: a careful engineer gets it right, a hasty one misses an edge case.
- Different from these existing tasks: {existing}.

Return only a JSON object with these keys:
  "name": short lowercase identifier,
  "function": the function name,
  "signature": the def line, e.g. "def f(s: str) -> int:",
  "spec": the specification,
  "reference": complete Python source of the function (plus any helpers it needs),
  "edge_cases": a list of 5 to 8 argument lists that probe the edge rules, e.g. [["a"], [""]],
  "sampler": complete Python source of "def sample(rng):" returning one argument tuple from a random.Random
}}"""

IMPLEMENT_PROMPT = """Implement this Python function exactly as specified. Standard library only.

{signature}
    \"\"\"{spec}\"\"\"

Return only the complete function source in one ```python block."""

_CHECK_SOURCE = """
import json, random, sys
ns = {}
exec(open("candidate.py").read(), ns)
data = json.load(open("inputs.json"))
fn = ns[data["function"]]
out = []
for args in data["inputs"]:
    try:
        out.append(["ok", fn(*args)])
    except Exception as exc:
        out.append(["error", type(exc).__name__])
print(json.dumps(out))
"""

_SAMPLE_SOURCE = """
import json, random
ns = {}
exec(open("sampler.py").read(), ns)
rng = random.Random(0)
print(json.dumps([list(ns["sample"](rng)) for _ in range(%d)]))
"""


def _run(files: dict, script: str, timeout: float = 20.0) -> Optional[str]:
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            Path(tmp, name).write_text(text)
        Path(tmp, "main.py").write_text(script)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "main.py"], cwd=tmp, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return None
        return proc.stdout if proc.returncode == 0 else None


def _json_object(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


def _code_block(text: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", text or "", re.DOTALL)
    return match.group(1) if match else (text or "")


def _outputs(source: str, function: str, inputs: list) -> Optional[list]:
    out = _run(
        {"candidate.py": source, "inputs.json": json.dumps({"function": function, "inputs": inputs})}, _CHECK_SOURCE
    )
    return json.loads(out) if out else None


def _is_jsonish(value) -> bool:
    if value is None or type(value) in (int, str, bool):
        return True
    return type(value) is list and all(_is_jsonish(v) for v in value)


def validate(candidate: dict, implementer: OpenAI, implement_model: str, agreement: float) -> tuple:
    """(kept, reason). Runs the reference twice (determinism), checks types, and compares an independent
    implementation written from the specification alone."""
    keys = ("name", "function", "signature", "spec", "reference", "edge_cases", "sampler")
    if not all(k in candidate for k in keys):
        return False, "missing keys"
    sampled = _run({"sampler.py": candidate["sampler"]}, _SAMPLE_SOURCE % SAMPLES)
    if not sampled:
        return False, "sampler failed"
    inputs = [list(a) for a in candidate["edge_cases"]] + json.loads(sampled)
    first = _outputs(candidate["reference"], candidate["function"], inputs)
    if first is None or first != _outputs(candidate["reference"], candidate["function"], inputs):
        return False, "reference failed or is nondeterministic"
    if any(kind != "ok" or not _is_jsonish(value) for kind, value in first):
        return False, "reference raised or returned a non-JSON type"
    if len({json.dumps(v) for _, v in first}) < 4:
        return False, "outputs too uniform to test anything"
    reply = (
        implementer.chat.completions.create(
            model=implement_model,
            temperature=0.0,
            max_tokens=12000,
            messages=[{"role": "user", "content": IMPLEMENT_PROMPT.format(**candidate)}],
        )
        .choices[0]
        .message.content
    )
    other = _outputs(_code_block(reply), candidate["function"], inputs)
    if other is None:
        return False, "independent implementation failed to run"
    agree = sum(a == b for a, b in zip(first, other, strict=False)) / len(inputs)
    if agree < agreement:
        return False, f"spec ambiguous: independent implementation agrees on {agree:.0%}"
    candidate["validation"] = {"inputs": len(inputs), "agreement": agree, "implementer": implement_model}
    return True, f"kept (agreement {agree:.0%})"


def generate_one(client: OpenAI, model: str, topic: str, existing: list) -> Optional[dict]:
    reply = (
        client.chat.completions.create(
            model=model,
            temperature=0.8,
            max_tokens=16000,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": GENERATE_PROMPT.format(topic=topic, existing=", ".join(existing))}],
        )
        .choices[0]
        .message.content
    )
    candidate = _json_object(re.sub(r"<think>.*?</think>", "", reply or "", flags=re.DOTALL))
    if candidate is not None:
        candidate["generated_with"] = f"nebius: {model}"
        candidate["topic"] = topic
    return candidate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--generator", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    ap.add_argument("--implementer", default="moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--agreement", type=float, default=0.97)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--split",
        choices=("train", "eval"),
        default="eval",
        help="eval draws the eval topics, train the training topics; written on each family kept",
    )
    args = ap.parse_args()
    client = OpenAI(base_url=NEBIUS_BASE_URL, api_key=os.environ["NEBIUS_API_KEY"])
    kept = json.loads(args.out.read_text()) if args.out.exists() else []
    existing = [f.name for f in FAMILIES] + [f["name"] for f in kept]
    pool = TRAIN_TOPICS if args.split == "train" else TOPICS
    topics = random.Random(args.seed).sample(pool, min(args.candidates, len(pool)))

    def attempt(topic: str):
        candidate = generate_one(client, args.generator, topic, existing)
        if candidate is None:
            return topic, None, "generator reply was not JSON"
        ok, reason = validate(candidate, client, args.implementer, args.agreement)
        return topic, candidate if ok else None, reason

    with cf.ThreadPoolExecutor(8) as pool:
        for topic, candidate, reason in pool.map(attempt, topics):
            print(f"{topic:45s} {reason}", flush=True)  # noqa: T201 — CLI output
            if candidate and candidate["name"] not in existing:
                candidate["split"] = args.split
                kept.append(candidate)
                existing.append(candidate["name"])
    args.out.write_text(json.dumps(kept, indent=1) + "\n")
    print(f"{len(kept)} generated families in {args.out}")  # noqa: T201 — CLI output


if __name__ == "__main__":
    main()

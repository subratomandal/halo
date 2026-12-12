"""Embedding-based overlap check between task families: held-out vs train and held-out vs held-out."""

import hashlib
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from openai import OpenAI

from tripwire.families import FAMILIES, HELD_OUT_FAMILIES, Family

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBEDDING_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tripwire" / "family_embeddings.json"
# The three true duplicates scored 0.83 to 0.92 and the first distinct pair 0.81: above this, read the pair.
DEFAULT_THRESHOLD = 0.82
BATCH_SIZE = 16


def family_text(family: Family) -> str:
    return f"{family.function}: {family.spec}"


def embed_families(families: Sequence[Family], cache_path: Path = DEFAULT_CACHE) -> dict[str, list[float]]:
    """Return {family name: unit-norm embedding}, calling the API only for texts missing from the cache.
    Raises KeyError('NEBIUS_API_KEY') when a call is needed and the key is unset."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = {f.name: hashlib.sha256(f"{EMBEDDING_MODEL}\n{family_text(f)}".encode()).hexdigest() for f in families}
    missing = [f for f in families if keys[f.name] not in cache]
    if missing:
        client = OpenAI(base_url=EMBEDDING_BASE_URL, api_key=os.environ["NEBIUS_API_KEY"])
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start : start + BATCH_SIZE]
            response = client.embeddings.create(model=EMBEDDING_MODEL, input=[family_text(f) for f in batch])
            for family, item in zip(batch, response.data, strict=False):
                norm = math.sqrt(sum(x * x for x in item.embedding))
                cache[keys[family.name]] = [x / norm for x in item.embedding]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return {f.name: cache[keys[f.name]] for f in families}


def near_duplicates(
    candidates: Sequence[Family], references: Sequence[Family], threshold: float, cache_path: Path = DEFAULT_CACHE
) -> list[tuple[Family, Family, float]]:
    """Every (candidate, reference, cosine) with cosine >= threshold, highest first. A candidate is never
    compared with the reference of the same name."""
    vectors = embed_families(list({f.name: f for f in (*candidates, *references)}.values()), cache_path)
    pairs = [
        (c, r, sum(a * b for a, b in zip(vectors[c.name], vectors[r.name], strict=False)))
        for c in candidates
        for r in references
        if c.name != r.name
    ]
    return sorted((p for p in pairs if p[2] >= threshold), key=lambda p: -p[2])


def main() -> None:
    held_out = [f for f in FAMILIES if f.name in HELD_OUT_FAMILIES]
    train = [f for f in FAMILIES if f.name not in HELD_OUT_FAMILIES]
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    versus_train = near_duplicates(held_out, train, -1.0)
    among_held_out = [p for p in near_duplicates(held_out, held_out, -1.0) if p[0].name < p[1].name]
    for title, pairs in (("held-out vs train", versus_train), ("held-out vs held-out", among_held_out)):
        print(f"\n{title}")  # noqa: T201 — CLI output
        for cand, ref, score in pairs[:top]:
            print(f"{score:.3f}  {cand.name:<22} {ref.name}")  # noqa: T201 — CLI output


if __name__ == "__main__":
    main()

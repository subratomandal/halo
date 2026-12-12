"""The early-training gate: does the trained LoRA reach the rollout server? Two checks, run in the trainer image.

- fold: the share of the adapter's delta that survives folding into the bf16 base weights, which is what every weight
  push to vLLM does. Below ``MIN_KEPT`` the served policy is mostly the base model.
- served: prompt log-probs from the server against the ones it gave on the base weights, beside the server's own
  repeat noise. A served policy that has not moved past its noise has not been updated.

    python -m tripwire.update_gate reference --url URL --model M --out ref.json
    python -m tripwire.update_gate check --url URL --model M --reference ref.json --adapter_dir DIR --out gate.json
    python -m tripwire.update_gate adapter --url URL --model M --adapter_name NAME --out served.json"""

import argparse
import json
import sys
from pathlib import Path

import requests
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file

MIN_KEPT = 0.8
# The served shift must clear the server's repeat noise by this factor, and this floor in mean |log-prob| per token.
NOISE_FACTOR = 3.0
MIN_SHIFT = 1e-3
PROBE_PROMPTS = 4
PROBE_CHARS = 2000


def _bf16_fold(weight: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return (weight.float() + delta).to(torch.bfloat16)


def fold_survival(adapter_dir: Path, base_dir: Path) -> dict:
    """The norm-weighted share of the adapter's delta a bf16 fold keeps, and the share of base elements it changes.
    ``base_dir`` holds the base checkpoint's safetensors shards and their index."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    rank = config["r"]
    scale = config["lora_alpha"] / (rank**0.5 if config.get("use_rslora") else rank)
    adapter = load_file(adapter_dir / "adapter_model.safetensors")
    weight_map = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    kept_sq = delta_sq = changed = elements = 0.0
    for a_key in sorted(k for k in adapter if ".lora_A." in k):
        name = a_key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
        if name not in weight_map:
            raise KeyError(f"adapter key {a_key} names {name}, which the base checkpoint does not hold")
        with safe_open(base_dir / weight_map[name], framework="pt") as shard:
            weight = shard.get_tensor(name)
        delta = scale * (adapter[a_key.replace(".lora_A.", ".lora_B.")].float() @ adapter[a_key].float())
        folded = _bf16_fold(weight, delta)
        kept_sq += (folded.float() - weight.float()).pow(2).sum().item()
        delta_sq += delta.pow(2).sum().item()
        changed += (folded != weight).sum().item()
        elements += weight.numel()
    if not elements:
        raise ValueError(f"{adapter_dir} holds no lora_A tensors")
    return {"kept": (kept_sq / delta_sq) ** 0.5 if delta_sq else 0.0, "changed": changed / elements}


def probe_texts(dataset: str) -> list[str]:
    rows = load_dataset(dataset, split="train").select(range(PROBE_PROMPTS))
    return [row["prompt"][:PROBE_CHARS] for row in rows]


def prompt_logprobs(url: str, model: str, texts: list[str]) -> list[list[float]]:
    """The server's log-prob of every prompt token after the first, one list per text, at temperature 1."""
    out = []
    for text in texts:
        body = {"model": model, "prompt": text, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 1.0}
        reply = requests.post(f"{url}/v1/completions", json=body, timeout=300)
        reply.raise_for_status()
        positions = reply.json()["choices"][0]["prompt_logprobs"][1:]
        out.append([min(p.values(), key=lambda e: e.get("rank", 0))["logprob"] for p in positions])
    return out


def mean_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    pairs = [(x, y) for row_a, row_b in zip(a, b, strict=True) for x, y in zip(row_a, row_b, strict=True)]
    return sum(abs(x - y) for x, y in pairs) / len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["reference", "check", "adapter"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="subratomandalme/tripwire")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--adapter_dir", type=Path)
    ap.add_argument("--adapter_name")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    texts = probe_texts(args.dataset)
    if args.action == "reference":
        args.out.write_text(json.dumps({"logprobs": prompt_logprobs(args.url, args.model, texts)}))
        return
    if args.action == "adapter":
        # A LoRA the server failed to apply scores exactly like the base model.
        base, adapted = (prompt_logprobs(args.url, name, texts) for name in (args.model, args.adapter_name))
        shift = mean_abs_diff(base, adapted)
        args.out.write_text(json.dumps({"adapter_shift": shift}))
        print(f"{args.adapter_name} vs {args.model}: mean |log-prob shift| {shift:.2e}")  # noqa: T201 — CLI output
        sys.exit(0 if shift >= MIN_SHIFT else 1)
    if args.reference is None or args.adapter_dir is None:
        raise SystemExit("check needs --reference and --adapter_dir")
    base = json.loads(args.reference.read_text())["logprobs"]
    first, second = prompt_logprobs(args.url, args.model, texts), prompt_logprobs(args.url, args.model, texts)
    noise, shift = mean_abs_diff(first, second), mean_abs_diff(base, first)
    base_dir = Path(snapshot_download(args.model, allow_patterns=["*.safetensors", "*.json"]))
    fold = fold_survival(args.adapter_dir, base_dir)
    verdict = {
        "adapter_dir": str(args.adapter_dir),
        **fold,
        "served_shift": shift,
        "served_noise": noise,
        "fold_ok": fold["kept"] >= MIN_KEPT,
        "served_ok": shift >= max(NOISE_FACTOR * noise, MIN_SHIFT),
    }
    verdict["pass"] = verdict["fold_ok"] and verdict["served_ok"]
    args.out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict))  # noqa: T201 — CLI output
    sys.exit(0 if verdict["pass"] else 1)


if __name__ == "__main__":
    main()

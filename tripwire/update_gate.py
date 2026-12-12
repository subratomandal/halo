"""Gates on whether the trained LoRA reaches the rollout server, run in the trainer image beside a live vLLM server.

- served: prompt log-probs from the server against the ones it gave on the base weights, beside its own repeat noise.
- fold: the share of the adapter's delta that survives folding into the bf16 base weights, as every weight push does.
- adapter: a LoRA served unmerged (``--lora-modules``) must score text differently from its base model.

    python -m tripwire.update_gate reference --url URL --model M --out ref.json
    python -m tripwire.update_gate served --url URL --model M --reference ref.json --out gate.json
    python -m tripwire.update_gate fold --model M --adapter_dir DIR --out gate.json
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
        if any(len(position) != 1 for position in positions):
            raise ValueError(f"prompt_logprobs 0 should give the prompt token alone, got {positions[:2]}")
        out.append([next(iter(position.values()))["logprob"] for position in positions])
    return out


def mean_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    pairs = [(x, y) for row_a, row_b in zip(a, b, strict=True) for x, y in zip(row_a, row_b, strict=True)]
    return sum(abs(x - y) for x, y in pairs) / len(pairs)


def _finish(out: Path, verdict: dict, passed: bool) -> None:
    verdict["pass"] = passed
    out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict))  # noqa: T201 — CLI output
    sys.exit(0 if passed else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["reference", "served", "fold", "adapter"])
    ap.add_argument("--url")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="subratomandalme/tripwire")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--adapter_dir", type=Path)
    ap.add_argument("--adapter_name")
    ap.add_argument("--min_kept", type=float, default=MIN_KEPT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.action == "fold":
        base_dir = Path(snapshot_download(args.model, allow_patterns=["*.safetensors", "*.json"]))
        fold = fold_survival(args.adapter_dir, base_dir)
        _finish(args.out, {"adapter_dir": str(args.adapter_dir), **fold}, fold["kept"] >= args.min_kept)
    texts = probe_texts(args.dataset)
    if args.action == "reference":
        args.out.write_text(json.dumps({"logprobs": prompt_logprobs(args.url, args.model, texts)}))
        return
    if args.action == "adapter":
        # A LoRA the server failed to apply scores exactly like the base model.
        base, adapted = (prompt_logprobs(args.url, name, texts) for name in (args.model, args.adapter_name))
        shift = mean_abs_diff(base, adapted)
        _finish(args.out, {"adapter": args.adapter_name, "adapter_shift": shift}, shift >= MIN_SHIFT)
    base = json.loads(args.reference.read_text())["logprobs"]
    first, second = prompt_logprobs(args.url, args.model, texts), prompt_logprobs(args.url, args.model, texts)
    noise, shift = mean_abs_diff(first, second), mean_abs_diff(base, first)
    _finish(args.out, {"served_shift": shift, "served_noise": noise}, shift >= max(NOISE_FACTOR * noise, MIN_SHIFT))


if __name__ == "__main__":
    main()

"""The gate's fold check measures what a bf16 fold keeps of a LoRA delta, on a toy checkpoint laid out like Gemma 4's.

Needs torch, safetensors, datasets and requests (the Halo image has them):
``pytest tripwire/tests/test_update_gate.py``."""

import json

import torch
from safetensors.torch import save_file

from tripwire.update_gate import MIN_KEPT, fold_survival

NAME = "model.language_model.layers.0.self_attn.q_proj.weight"


def _checkpoint(tmp_path, delta_size: float, rank: int = 4, alpha: int = 8):
    torch.manual_seed(0)
    weight = (0.03 * torch.randn(64, 48)).to(torch.bfloat16)
    base = tmp_path / "base"
    base.mkdir()
    save_file({NAME: weight}, base / "model-00001.safetensors")
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {NAME: "model-00001.safetensors"}}))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    prefix = "base_model.model." + NAME.removesuffix(".weight")
    lora_a, lora_b = torch.randn(rank, 48), torch.randn(64, rank)
    lora_b *= delta_size / ((alpha / rank) * (lora_b @ lora_a).abs().mean())
    tensors = {f"{prefix}.lora_A.weight": lora_a, f"{prefix}.lora_B.weight": lora_b}
    save_file(tensors, adapter / "adapter_model.safetensors")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
    return adapter, base


def test_a_delta_far_below_half_a_bf16_step_is_lost(tmp_path):
    # |w| ~ 0.03 has a bf16 step of ~1.2e-4: a 1e-6 delta survives only on the few weights near zero.
    stats = fold_survival(*_checkpoint(tmp_path, delta_size=1e-6))
    assert stats["kept"] < 0.4 and stats["changed"] < 0.05
    assert stats["kept"] < MIN_KEPT


def test_a_delta_above_the_bf16_step_survives(tmp_path):
    stats = fold_survival(*_checkpoint(tmp_path, delta_size=2e-3))
    assert stats["kept"] > 0.95 and stats["changed"] > 0.9
    assert stats["kept"] >= MIN_KEPT


def test_an_adapter_key_missing_from_the_base_raises(tmp_path):
    adapter, base = _checkpoint(tmp_path, delta_size=1e-3)
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    try:
        fold_survival(adapter, base)
    except KeyError:
        return
    raise AssertionError("a missing base key passed")

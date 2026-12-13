"""Parses a Tripwire training recipe the way the training script does and builds its environment, without loading a
model or starting a process group: an unknown key or a bad environment knob fails here instead of on GPUs.

  python -m tripwire.recipe examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora.yaml
"""

import argparse

import yaml

import tripwire.environment  # noqa: F401  registers the environment
from halo.configs.parser import HaloArgumentParser
from halo.environments.registry import build_environment
from scripts.training.grpo import environmental as script


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recipe", help="path of a Tripwire recipe YAML")
    with open(ap.parse_args().recipe) as fh:
        raw = yaml.safe_load(fh)
    # TrainingArguments refuses bf16 without a GPU; the check needs none, so it parses the recipe as a CPU run.
    values = {**raw, "bf16": False, "use_cpu": True}
    parsed = HaloArgumentParser(
        (
            script.EnvironmentalGRPOScriptArguments,
            script.EnvironmentConfig,
            script.AsyncRolloutConfig,
            script.GRPOConfig,
            script.ModelArguments,
            script.ParallelismArguments,
        )
    ).parse_dict(values)
    env = build_environment(raw["environment_type"], raw.get("environment_kwargs") or {})
    print(  # noqa: T201 — CLI output
        f"recipe ok: {len(parsed)} config groups; environment {type(env).__name__}, "
        f"tool pay {env.tool_success_reward}, max_turns {env.max_turns}"
    )


if __name__ == "__main__":
    main()

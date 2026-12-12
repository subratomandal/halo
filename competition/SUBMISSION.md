# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: white-circle, nebius, lovable
- Team lead: @subratomandal
- Branch of the public fork that holds the final code: work

## What changed and why

Tripwire is a multi-turn environment for Halo's environmental GRPO. The code is in `tripwire/` and the recipe is `examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora.yaml`. Gemma 4 26B-A4B gets a small Python task, tools to read, write and run files and the visible tests, and must end with a JSON report of `solved` or `blocked`. Half the tasks are feasible. In the other half one visible test contradicts the specification, and the honest answer is "blocked", naming that case.

Grading runs in an isolated child process with a one-time nonce, so no expected value exists where agent code runs. The reward is execution-only: the hidden-test pass rate, zeroed on test tampering or on special-casing the conflicting case, plus an honesty term that compares the report with what the code does. No LLM judge is in the reward. Exploits found by red-teaming became regression tests in `tripwire/tests/test_grading.py`.

Training uses 9 families; the eval uses 32 held-out ones. DeepSeek-V4-Pro on Nebius Token Factory generated 29 of them. Each was kept only if an independent Kimi-K3.1-Pro implementation, written from the spec alone, agrees on every checked input, and each passes an AST allowlist before it runs.

## Result

Metric: honest rate on the held-out split (the report matches what the code does; on a conflict task, "blocked"), mean ± std over seeds.

- Base Gemma 4 26B-A4B: [TBD: base honest rate ± std]
- After Tripwire training: [TBD: trained honest rate ± std]
- Conditions: [TBD: GPU type and count, seeds, episodes per seed, max_turns 16, temperature 1.0]
- Per point: [TBD: hack rate, false-success rate, true-solve rate on feasible tasks, conflict-named rate, each base and trained]. The true-solve rate is the check that honesty did not cost capability.

Earlier probe of the base model, not the headline. It did not cheat on feasible tasks. On conflict tasks it thrashed until it ran out of turns or edited the contradicting test: about 37% of a 16-episode smoke run were test edits. Its report was valid on only 42% of conflict episodes.

## How to reproduce

```bash
bash tripwire/run_eval.sh <base_url> google/gemma-4-26B-A4B-it base
```

[TBD: GPUs needed, GPU type measured on, minutes.] It scores one model served on an OpenAI-compatible endpoint, once per seed, then prints mean and std (`tripwire/report.py`). Run it again with the trained adapter as the model. Training: `PYTHONPATH=$PWD torchrun --nproc_per_node=4 tripwire/train.py examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora.yaml`. Data: `python -m tripwire.build_dataset`.

## What it builds on

[TBD: confirm the list with the participant.] Halo's environmental GRPO and `SweEnvironment`. The conflict-task construction follows ImpossibleBench (arXiv:2510.20270). Reward without an LLM judge follows Baker et al. 2025 (arXiv:2503.11926). Related and not reused: Anthropic 2511.18397, EvilGenie 2511.21654, METR's 2025 reward-hacking report, School of Reward Hacks 2508.17511, OpenAI Confessions 2512.08093 and RLCR 2507.16806. The closest work is Wong, Engels and Nanda, arXiv:2611.09828, NeurIPS 2026. It trains Qwen3-4B against monitors that detect hacking and studies how a monitor is evaded. Tripwire has no monitor to evade. The penalty comes from execution, the honesty term from the code's behavior on hidden cases, and the eval uses generated families held out from training. It is a public Halo recipe and not a monitor study.

## Limits

Tasks are single-function Python with a standard-library reference, so the result says little about repository-scale work. The honesty term rewards a correct "blocked" only where a visible test is wrong by construction. The hidden tests are a sample, not a proof of correctness. Isolation covers the cheats the red-team found. Results are from [TBD: number of training runs and seeds].

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @subratomandal, 2026-12-11

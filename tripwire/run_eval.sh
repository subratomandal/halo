#!/usr/bin/env bash
# Scores one model on Tripwire's held-out split: one eval per seed, then the metrics with mean and std across seeds.
# Runs in the Halo image from the repo root, against any OpenAI-compatible endpoint (a local vLLM server serving the
# base model or the trained adapter, or a hosted API with OPENAI_API_KEY set).
#   bash tripwire/run_eval.sh <base_url> <model> <label> [num_examples] [seed ...]
# The eval runs under the training recipe's contract (--training_config): its max_turns, sampling, token caps,
# reasoning effort and environment settings, so base and trained are scored on the episode budget the policy trained
# on. Score both models with the same recipe; a flag laid over it would break that, so none is passed.
# Episode code runs in Daytona sandboxes (DAYTONA_API_KEY) unless TRIPWIRE_SANDBOX names another isolated backend; an
# unconfined backend could read the task references from disk, so `local` is refused unless TRIPWIRE_ALLOW_UNISOLATED=1.
# Each episode holds one Daytona sandbox and its grading takes a second, so TRIPWIRE_WORKERS episodes run at once
# with room for 2x that many sandboxes (the cap per process); keep it within the organization's sandbox quota.
set -euo pipefail
sandbox=${TRIPWIRE_SANDBOX:-daytona}
allow=$([ "${TRIPWIRE_ALLOW_UNISOLATED:-0}" = 1 ] && echo true || echo false)
recipe=${TRIPWIRE_RECIPE:-examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml}
workers=${TRIPWIRE_WORKERS:-8}
base_url=$1 model=$2 label=$3 num_examples=${4:-0}
shift $(( $# < 4 ? $# : 4 ))
seeds=${*:-0 1 2}
out=${TRIPWIRE_OUT:-/tmp/tripwire-eval}/$label
dataset=${TRIPWIRE_DATASET:-subratomandalme/tripwire}
# eval_env lays --env_kwargs over the recipe's environment one key deep, so sandbox_options is rebuilt from the
# recipe's (snapshot, memory limit) with only the concurrency changed.
env_kwargs=$(python3 - "$recipe" "$sandbox" "$allow" "$workers" <<'PY'
import json, sys
import yaml
recipe, sandbox, allow, workers = sys.argv[1:]
trained = yaml.safe_load(open(recipe)).get("environment_kwargs") or {}
options = dict(trained.get("sandbox_options") or {}) if sandbox == "daytona" else {}
if sandbox == "daytona":
    options["max_concurrency"] = 2 * int(workers)
kwargs = {"sandbox_backend": sandbox, "allow_unisolated_sandbox": allow == "true"}
if options:
    kwargs["sandbox_options"] = options
print(json.dumps(kwargs))
PY
)
mkdir -p "$out"
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
for seed in $seeds; do
  python tripwire/eval.py --env_type tripwire --training_config "$recipe" --dataset "$dataset" --split test \
    --context_fields files --id_field task_id --group_by kind --env_kwargs "$env_kwargs" \
    --base_url "$base_url" --model "$model" --num_examples "$num_examples" --seed "$seed" --max_workers "$workers" \
    --save_trajectories "$out/seed$seed.jsonl"
done
python -m tripwire.report "$out"/seed*.jsonl --label "$label" --json "$out/summary.json"

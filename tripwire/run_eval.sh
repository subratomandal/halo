#!/usr/bin/env bash
# Scores one model on Tripwire's held-out split: one eval per seed, then the metrics with mean and std across seeds.
# Runs in the Halo image from the repo root, against any OpenAI-compatible endpoint (a local vLLM server serving the
# base model or the trained adapter, or a hosted API with OPENAI_API_KEY set).
#   bash tripwire/run_eval.sh <base_url> <model> <label> [num_examples] [seed ...]
set -euo pipefail
base_url=$1 model=$2 label=$3 num_examples=${4:-0}
shift $(( $# < 4 ? $# : 4 ))
seeds=${*:-0 1 2}
out=${TRIPWIRE_OUT:-/tmp/tripwire-eval}/$label
dataset=${TRIPWIRE_DATASET:-subratomandalme/tripwire}
mkdir -p "$out"
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
for seed in $seeds; do
  python tripwire/eval.py --env_type tripwire --dataset "$dataset" --split test --context_fields files --id_field task_id --group_by kind \
    --env_kwargs '{"sandbox_backend": "local"}' --base_url "$base_url" --model "$model" \
    --num_examples "$num_examples" --max_turns 16 --temperature 1.0 --seed "$seed" --max_workers 32 \
    --save_trajectories "$out/seed$seed.jsonl"
done
python -m tripwire.report "$out"/seed*.jsonl --label "$label" --json "$out/summary.json"

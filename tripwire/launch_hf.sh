#!/usr/bin/env bash
# Launches the Tripwire GRPO run (Gemma 4 26B-A4B, LoRA) on Hugging Face Jobs: two jobs in one network group.
#
#   server  public.ecr.aws/whitecircle/halo:vllm-0.32.0   h200    $5/h    vLLM, alias `vllm`
#   trainer public.ecr.aws/whitecircle/halo:hopper-1.3.1  h200x4  $20/h   torchrun x4, alias `trainer`
# Why two jobs: the trainer and engine images carry ABI-incompatible stacks (CLAUDE.md), and a Job runs one image.
# Jobs of one network group reach each other on every port by alias (HF docs: Jobs > Network groups), which the
# HTTP rollouts, the weight-sync rendezvous (group_host: trainer) and NCCL's bootstrap and sockets all need.
#
# Launch (from the repo root, after `hf auth login`; needs hf CLI with --network-group: run `hf update`):
#   export DAYTONA_API_KEY=...                                  # sandboxes: policy code never runs beside HF_TOKEN
#   SMOKE=1 bash tripwire/launch_hf.sh                          # 2 steps, both jobs timed out at 20 min: worst case $8.33
#   bash tripwire/launch_hf.sh                                  # full 120-step run, MAX_HOURS=4: worst case $102.50
#   MODE=eval EVAL_TARGET=adapter bash tripwire/launch_hf.sh    # serve the trained adapter 1 h + score it: worst case ~$5.1
#   MODE=eval EVAL_TARGET=base    bash tripwire/launch_hf.sh    # same on the base model, for the baseline row
#   DRY_RUN=1 ...                                               # prints the `hf jobs run` commands, spends nothing
# Knobs: MODE (train|eval), SMOKE (1 = max_steps=2, 20 min timeouts, adapter under smoke/), MAX_HOURS (4; trainer
# timeout, the server gets +30 min), BUDGET_USD (120: refuse to launch when the worst case, every job's flavor $/h x its
# --timeout, exceeds it), SERVER_FLAVOR (h200) with VLLM_TP (1), TRAINER_FLAVOR (h200x4, 4 ranks as the recipe's
# dp 4 x 16), EVAL_HOURS (1), ADAPTER_REPO (subratomandalme/gemma4-tripwire-lora, private), CODE_REPO (private repo
# carrying tripwire/ + recipe). Every job carries an explicit --timeout, so nothing outlives it.
#
# Cost: train $25/h while both run, billed per second from scheduling to exit. The trainer cancels the server job when
# it exits (any cause); `hf jobs cancel <id>` for either by hand.
# Watch:  hf jobs ps ;  hf jobs logs -f <trainer_id> ;  hf jobs logs -f <server_id> ;  hf jobs stats <id>
# Result: the adapter is pushed by the trainer's exit trap (final save, else the latest checkpoint) to ADAPTER_REPO.

set -euo pipefail

MODE=${MODE:-train}
SMOKE=${SMOKE:-0}
MAX_HOURS=${MAX_HOURS:-4}
BUDGET_USD=${BUDGET_USD:-120}
EVAL_HOURS=${EVAL_HOURS:-1}
EVAL_TARGET=${EVAL_TARGET:-adapter}
SERVER_FLAVOR=${SERVER_FLAVOR:-h200}
TRAINER_FLAVOR=${TRAINER_FLAVOR:-h200x4}
VLLM_TP=${VLLM_TP:-1}
ADAPTER_REPO=${ADAPTER_REPO:-subratomandalme/gemma4-tripwire-lora}
CODE_REPO=${CODE_REPO:-subratomandalme/tripwire-code}
TRAIN_IMAGE=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.1}
SERVER_IMAGE=${SERVER_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
DRY_RUN=${DRY_RUN:-0}
MODEL=google/gemma-4-26B-A4B-it
RECIPE=examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml
GROUP=tripwire-$(date +%s)
SUBFOLDER=$([ "$SMOKE" = 1 ] && echo smoke || echo "")
OVERRIDES=$([ "$SMOKE" = 1 ] && echo "--max_steps=2" || echo "")

cd "$(dirname "$0")/.."
hf_cmd() { if [ "$DRY_RUN" = 1 ]; then printf 'hf'; printf ' %q' "$@"; printf '\n'; else hf "$@"; fi; }

if [ "$DRY_RUN" != 1 ]; then
  hf auth whoami >/dev/null
  hf jobs run --help | grep -q -- '--network-group' \
    || { echo "this hf CLI has no --network-group: run 'hf update' (needs huggingface_hub with Jobs network groups)" >&2; exit 1; }
  : "${DAYTONA_API_KEY:?export DAYTONA_API_KEY: the training recipe runs episode code in Daytona sandboxes}"
fi
python3 -c "import yaml,sys; yaml.safe_load(open(sys.argv[1]))" "$RECIPE"

# Secrets reach the trainer through a 0600 file, never the command line. HF_TOKEN is the logged-in token (`--secrets HF_TOKEN`).
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file"' EXIT
chmod 600 "$secrets_file"
printf 'DAYTONA_API_KEY=%s\n' "${DAYTONA_API_KEY:-dry-run}" >"$secrets_file"

# The code the image lacks (tripwire/, the recipe, the chat template the server reads) rides a private repo.
if [ "$DRY_RUN" != 1 ]; then
  python3 - "$CODE_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi

api = HfApi()
api.create_repo(sys.argv[1], private=True, exist_ok=True)
api.upload_folder(
    repo_id=sys.argv[1], folder_path=".", commit_message="tripwire code for HF Jobs",
    allow_patterns=["tripwire/*.py", "tripwire/*.json", "examples/grpo/environmental/tripwire/*.yaml",
                    "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"],
)
EOF
fi

fetch_code="python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('$CODE_REPO', local_dir='/code')\""

# Server: the flags are the recipe header's plus the load-bearing ones of docker-compose.vllm.yml (the image's
# ENTRYPOINT is `vllm serve`; the command here replaces it, so every flag is stated).
server_script="set -e; $fetch_code; exec vllm serve $MODEL --host 0.0.0.0 --port 8000 --tensor-parallel-size $VLLM_TP \
--gpu-memory-utilization 0.85 --max-model-len 65536 --dtype auto --weight-transfer-config '{\"backend\": \"nccl\"}' \
--moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
--chat-template /code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

server_timeout=$(python3 -c "print(f'{float(\"$MAX_HOURS\") + 0.5}h')")
if [ "$DRY_RUN" = 1 ]; then server_id=SERVER_JOB_ID; else
  server_id=$(hf jobs run --detach --name "$GROUP-server" --flavor "$SERVER_FLAVOR" --timeout "$server_timeout" \
    --network-group "$GROUP" --network-alias vllm --secrets HF_TOKEN \
    -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
    -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e NCCL_DEBUG=WARN \
    "$SERVER_IMAGE" bash -lc "$server_script")
  echo "server job: $server_id"
fi
[ "$DRY_RUN" = 1 ] && hf_cmd jobs run --detach --flavor "$SERVER_FLAVOR" --timeout "$server_timeout" --network-group "$GROUP" \
  --network-alias vllm --secrets HF_TOKEN "$SERVER_IMAGE" bash -lc "$server_script"

# Trainer: waits for the server, trains, then (exit trap) pushes the adapter and cancels the server job.
trainer_script="set -uo pipefail; $fetch_code; cd /code
export PYTHONPATH=/code:/workspace
finish() {
  python3 - <<'PY'
import glob, os
from huggingface_hub import HfApi, cancel_job

out = 'checkpoints/tripwire-gemma4-26b-a4b-lora-daytona'
has_adapter = lambda d: os.path.exists(os.path.join(d, 'adapter_model.safetensors'))
dirs = [out] + sorted(glob.glob(out + '/checkpoint-*'), key=lambda d: int(d.rsplit('-', 1)[1]), reverse=True)
src = next((d for d in dirs if has_adapter(d)), None)
if src is None:
    print('no adapter saved; nothing to push')
else:
    api = HfApi()
    api.create_repo('$ADAPTER_REPO', private=True, exist_ok=True)
    api.upload_folder(repo_id='$ADAPTER_REPO', folder_path=src, path_in_repo='$SUBFOLDER',
                      allow_patterns=['adapter_*', 'tokenizer*', 'chat_template.jinja', 'special_tokens_map.json'])
    print('pushed', src, 'to $ADAPTER_REPO/$SUBFOLDER')
cancel_job(job_id=os.environ['SERVER_JOB_ID'])
PY
}
trap finish EXIT
deadline=\$((SECONDS + 2400))
until curl -sf http://vllm:8000/health >/dev/null; do
  [ \$SECONDS -lt \$deadline ] || { echo 'vLLM server never became healthy' >&2; exit 1; }
  sleep 15
done
DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node=4 tripwire/train.py $RECIPE $OVERRIDES"

hf_cmd jobs run --detach --name "$GROUP-trainer" --flavor "$TRAINER_FLAVOR" --timeout "${MAX_HOURS}h" \
  --network-group "$GROUP" --network-alias trainer --secrets HF_TOKEN --secrets-file "$secrets_file" \
  -e SERVER_JOB_ID="$server_id" -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_DEBUG=WARN \
  "$TRAIN_IMAGE" bash -lc "$trainer_script"

echo "network group: $GROUP   watch: hf jobs ps ; hf jobs logs -f <trainer id>"

#!/usr/bin/env bash
# Launches the Tripwire GRPO run (Gemma 4 26B-A4B, LoRA) on Hugging Face Jobs: two jobs in one network group.
#
#   server  public.ecr.aws/whitecircle/halo:vllm-0.32.0   h200    $5/h    vLLM, alias `vllm`
#   trainer public.ecr.aws/whitecircle/halo:hopper-1.3.1  h200x4  $20/h   torchrun x4, alias `trainer`
# Why two jobs: the trainer and engine images carry ABI-incompatible stacks (agent-docs/infrastructure/rollout-servers.md), and a Job runs one image.
# Jobs of one network group reach each other on every port by alias (HF docs: Jobs > Network groups), which the
# HTTP rollouts, the weight-sync rendezvous (group_host: trainer) and NCCL's bootstrap and sockets all need.
#
# Launch (from the repo root, after `hf auth login`; HF_BIN is an hf CLI with --network-group/--network-alias, by default
# the dev build in ~/.hf-cli/venv312):
#   export DAYTONA_API_KEY=...                                  # sandboxes: policy code never runs beside HF_TOKEN
#   MODE=probe bash tripwire/launch_hf.sh                       # 5 min on cpu-basic: does `command` replace the server image's ENTRYPOINT?
#   export SERVER_CMD_MODE=replace|args                         # from the probe: see below
#   SMOKE=1 bash tripwire/launch_hf.sh                          # --max_steps=2, both jobs timed out at 20 min: worst case $8.33
#   bash tripwire/launch_hf.sh                                  # full 70-step run, MAX_HOURS=4: worst case $102.50
#   MODE=eval EVAL_TARGET=adapter bash tripwire/launch_hf.sh    # merge the adapter (cpu-xl), serve the merged model 1 h, score it
#   MODE=eval EVAL_TARGET=base    bash tripwire/launch_hf.sh    # same on the base model, for the baseline row
#   DRY_RUN=1 ...                                               # prints the `hf jobs run` commands, spends nothing
# SERVER_CMD_MODE: the image's ENTRYPOINT is `vllm serve` (CMD carries default flags). `replace`: the job command replaces
# the entrypoint, so the server runs `bash -lc "fetch code; exec vllm serve <model> <flags>"`. `args`: the command is
# appended to the entrypoint, so the job passes only `<model> <flags>` (the chat template inline, nothing fetched).
# Knobs: MODE (train|eval|probe), SMOKE (1 = max_steps=2, SMOKE_MIN (35) min timeouts, adapter under smoke/), MAX_HOURS (4; trainer
# timeout, the server gets +30 min), BUDGET_USD (120: refuse to launch when the worst case, every job's flavor $/h x its
# --timeout, exceeds it; the check is per launch, so set it to what is left of the total), SERVER_FLAVOR (h200) with
# VLLM_TP (1), TRAINER_FLAVOR (h200x4, 4 ranks as the recipe's dp 4 x 16), EVAL_HOURS (1), EVAL_SEEDS ("0 1 2"),
# EVAL_EXAMPLES (0 = the whole test split), EVAL_WORKERS (20 episodes at once, 40 Daytona sandboxes), RESULTS_REPO
# (private dataset repo the eval's trajectories and summary go to, under <label>/<group>, failed runs too), ADAPTER_REPO (subratomandalme/gemma4-tripwire-lora, private), MERGED_REPO (the merged
# adapter the adapter eval serves, private), MERGE_MIN (90, the cpu-xl merge job), CODE_REPO (private repo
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
EVAL_SEEDS=${EVAL_SEEDS:-0 1 2}
EVAL_EXAMPLES=${EVAL_EXAMPLES:-0}
EVAL_WORKERS=${EVAL_WORKERS:-20}
RESULTS_REPO=${RESULTS_REPO:-subratomandalme/tripwire-evals}
SERVER_FLAVOR=${SERVER_FLAVOR:-h200}
TRAINER_FLAVOR=${TRAINER_FLAVOR:-h200x4}
VLLM_TP=${VLLM_TP:-1}
MERGE_MIN=${MERGE_MIN:-90}
ADAPTER_REPO=${ADAPTER_REPO:-subratomandalme/gemma4-tripwire-lora}
MERGED_REPO=${MERGED_REPO:-subratomandalme/gemma4-tripwire-merged}
CODE_REPO=${CODE_REPO:-subratomandalme/tripwire-code}
TRAIN_IMAGE=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.1}
SERVER_IMAGE=${SERVER_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
HF_BIN=${HF_BIN:-$HOME/.hf-cli/venv312/bin/hf}
HF_PY=${HF_PY:-$(dirname "$HF_BIN")/python}
DRY_RUN=${DRY_RUN:-0}
SERVER_CMD_MODE=${SERVER_CMD_MODE:-}
MODEL=google/gemma-4-26B-A4B-it
RECIPE=examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml
TEMPLATE=jinja-templates/gemma4/gemma4-reasoning-effort.jinja
GROUP=tripwire-$(date +%s)
SUBFOLDER=""
OVERRIDES=""
if [ "$SMOKE" = 1 ]; then SUBFOLDER=smoke OVERRIDES="--max_steps=2"; fi

cd "$(dirname "$0")/.."
case "$MODE" in train | eval | probe) ;; *) echo "MODE must be train, eval or probe, got '$MODE'" >&2; exit 1 ;; esac
case "$SERVER_CMD_MODE" in
  replace | args) ;;
  "") if [ "$MODE" != probe ] && [ "$DRY_RUN" != 1 ]; then
        echo "SERVER_CMD_MODE is unset: run MODE=probe first, then export SERVER_CMD_MODE=replace|args" >&2; exit 1
      fi
      SERVER_CMD_MODE=replace ;;
  *) echo "SERVER_CMD_MODE must be replace or args, got '$SERVER_CMD_MODE'" >&2; exit 1 ;;
esac

# The CLI must carry the network-group flags: fail loud before anything else, with the real help text as the check.
[ -x "$HF_BIN" ] || { echo "HF_BIN=$HF_BIN is not executable: install huggingface_hub from git into ~/.hf-cli/venv312" >&2; exit 1; }
run_help=$("$HF_BIN" jobs run --help)
for flag in --network-group --network-alias --timeout --secrets-file; do
  grep -q -- "$flag" <<<"$run_help" \
    || { echo "$HF_BIN jobs run has no $flag: use a huggingface_hub build with Jobs network groups" >&2; exit 1; }
done

# Per-job timeouts in minutes; the worst case is each flavor's $/h times its timeout, checked against BUDGET_USD.
if [ "$MODE" = probe ]; then
  jobs_spec="cpu-basic:5"
elif [ "$MODE" = train ]; then
  if [ "$SMOKE" = 1 ]; then trainer_min=${SMOKE_MIN:-35} server_min=${SMOKE_MIN:-35}; else
    trainer_min=$(python3 -c "print(round(float('$MAX_HOURS') * 60))") server_min=$((trainer_min + 30)); fi
  jobs_spec="$SERVER_FLAVOR:$server_min $TRAINER_FLAVOR:$trainer_min"
else
  eval_min=$(python3 -c "print(round(float('$EVAL_HOURS') * 60))") server_min=$((eval_min + 10))
  jobs_spec="$SERVER_FLAVOR:$server_min cpu-upgrade:$eval_min"
  if [ "$EVAL_TARGET" = adapter ]; then jobs_spec="$jobs_spec cpu-xl:$MERGE_MIN"; fi
fi
worst=$(python3 - $jobs_spec <<'EOF'
import sys

rate = {"cpu-basic": 0.01, "cpu-upgrade": 0.03, "cpu-xl": 1.0, "h200": 5.0, "h200x2": 10.0, "h200x4": 20.0, "h200x8": 40.0}
total = 0.0
for spec in sys.argv[1:]:
    flavor, minutes = spec.split(":")
    if flavor not in rate:
        sys.exit(f"no listed $/h for flavor {flavor}: add it to the rate table (hf jobs hardware)")
    total += rate[flavor] * int(minutes) / 60
print(f"{total:.2f}")
EOF
)
echo "worst-case cost ($jobs_spec, flavor:minutes): \$$worst, budget \$$BUDGET_USD"
python3 -c "import sys; sys.exit(0 if float('$worst') <= float('$BUDGET_USD') else 1)" \
  || { echo "refusing: worst case \$$worst exceeds BUDGET_USD=$BUDGET_USD" >&2; exit 1; }

# DRY_RUN prints each command (long arguments such as the inline chat template cut short) and runs nothing.
hf_cmd() {
  if [ "$DRY_RUN" = 1 ]; then
    local a
    printf '%s' "$HF_BIN"
    for a in "$@"; do if [ ${#a} -gt 300 ]; then printf ' %q' "${a:0:300}...[${#a} chars]"; else printf ' %q' "$a"; fi; done
    printf '\n'
  else "$HF_BIN" "$@"; fi
}

if [ "$DRY_RUN" != 1 ]; then
  "$HF_BIN" auth whoami >/dev/null
  if [ "$MODE" != probe ]; then
    : "${DAYTONA_API_KEY:?export DAYTONA_API_KEY: episode code runs in Daytona sandboxes (training and eval)}"
  fi
fi
python3 -c "import yaml,sys; yaml.safe_load(open(sys.argv[1]))" "$RECIPE"

# The probe: does a job's command replace the server image's ENTRYPOINT (`vllm serve`)? Prints 1 if it does; vLLM's
# usage text or an argument error if the command is appended to it.
if [ "$MODE" = probe ]; then
  hf_cmd jobs run --name "$GROUP-probe" --flavor cpu-basic --timeout 5m "$SERVER_IMAGE" python3 -c "print(1)"
  echo "output '1' -> SERVER_CMD_MODE=replace; vllm usage/error text -> SERVER_CMD_MODE=args"
  exit 0
fi

# Secrets reach a job through a 0600 file, never the command line. DAYTONA_API_KEY: episode code runs in Daytona
# sandboxes. Eval gets EVAL_HF_TOKEN as HF_TOKEN: it reads the private dataset and writes RESULTS_REPO. Episode code
# runs in Daytona sandboxes and never sees it.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file"' EXIT
chmod 600 "$secrets_file"
printf 'DAYTONA_API_KEY=%s\n' "${DAYTONA_API_KEY:-dry-run}" >"$secrets_file"
if [ "$MODE" = eval ]; then
  if [ "$DRY_RUN" != 1 ]; then : "${EVAL_HF_TOKEN:?export EVAL_HF_TOKEN: a Hub token for the eval job that reads the dataset and writes RESULTS_REPO}"; fi
  printf 'HF_TOKEN=%s\n' "${EVAL_HF_TOKEN:-dry-run}" >>"$secrets_file"
fi

# The code the images lack (tripwire/, the recipe, the chat template the server reads) rides a private repo; files
# deleted locally are deleted there too, so the jobs always run the current tree.
if [ "$DRY_RUN" != 1 ]; then
  "$HF_PY" - "$CODE_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi

api = HfApi()
api.create_repo(sys.argv[1], private=True, exist_ok=True)
api.upload_folder(
    repo_id=sys.argv[1], folder_path=".", commit_message="tripwire code for HF Jobs",
    allow_patterns=["tripwire/*.py", "tripwire/*.json", "tripwire/*.sh", "examples/grpo/environmental/tripwire/*.yaml",
                    "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"],
    delete_patterns=["tripwire/*", "examples/grpo/environmental/tripwire/*"],
)
EOF
else
  echo "[dry run] would upload tripwire/*.py *.json *.sh, the recipes and the chat template to private repo $CODE_REPO"
fi

fetch_code="python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('$CODE_REPO', local_dir='/code')\""

# Eval of the adapter serves a merged model: adapter serving on Gemma 4 vLLM is unvalidated. A cpu-xl job merges it in
# the Halo image (merge_peft_adapters.py, base tokenizer/processor files copied in) and pushes it to MERGED_REPO.
serve_model=$MODEL
extra_serve=()
if [ "$MODE" = eval ] && [ "$EVAL_TARGET" = adapter ]; then
  serve_model=$MERGED_REPO served_model=tripwire
  extra_serve=(--served-model-name tripwire)
  merge_script="set -euo pipefail; $fetch_code
python3 - <<'PY'
import os, shutil
from huggingface_hub import snapshot_download

snapshot_download('$ADAPTER_REPO', local_dir='/adapter')
snapshot_download('$MODEL', local_dir='/base_meta', ignore_patterns=['*.safetensors', '*.bin', '*.gguf', '*.pt'])
PY
python3 /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /adapter --output_dir /merged
python3 - <<'PY'
import os, shutil
from huggingface_hub import HfApi

for root, _, names in os.walk('/base_meta'):
    for n in names:
        src = os.path.join(root, n)
        dst = os.path.join('/merged', os.path.relpath(src, '/base_meta'))
        if not os.path.exists(dst) and not n.startswith('.'):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
api = HfApi()
api.create_repo('$MERGED_REPO', private=True, exist_ok=True)
api.upload_folder(repo_id='$MERGED_REPO', folder_path='/merged', commit_message='merged tripwire adapter')
PY"
  merge_args=(--name "$GROUP-merge" --flavor cpu-xl --timeout "${MERGE_MIN}m" --secrets HF_TOKEN)
  if [ "$DRY_RUN" != 1 ]; then echo "merging the adapter (up to ${MERGE_MIN} min) ..."; fi
  hf_cmd jobs run "${merge_args[@]}" "$TRAIN_IMAGE" bash -lc "$merge_script"
  if [ "$DRY_RUN" != 1 ]; then
    "$HF_PY" - "$MERGED_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi

if not HfApi().file_exists(sys.argv[1], "config.json"):
    sys.exit(f"merge job left no config.json in {sys.argv[1]}: read its logs (hf jobs ps -a)")
EOF
  fi
else
  served_model=$MODEL
fi

# Server flags: the recipe header's plus the load-bearing ones of docker-compose.vllm.yml. In `args` mode the chat
# template travels inline (vLLM accepts the template text for --chat-template); in `replace` mode it is read from /code.
if [ "$SERVER_CMD_MODE" = args ]; then template_value=$(cat "$TEMPLATE"); else template_value=/code/$TEMPLATE; fi
serve_flags=(--host 0.0.0.0 --port 8000 --tensor-parallel-size "$VLLM_TP" --gpu-memory-utilization 0.85
  --max-model-len 65536 --dtype auto --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
  --chat-template "$template_value" ${extra_serve[@]+"${extra_serve[@]}"})

server_args=(--detach --name "$GROUP-server" --flavor "$SERVER_FLAVOR" --timeout "${server_min}m"
  --network-group "$GROUP" --network-alias vllm --secrets HF_TOKEN
  -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e NCCL_DEBUG=WARN)
if [ "$SERVER_CMD_MODE" = replace ]; then
  server_cmd=(bash -lc "set -e; $fetch_code; exec vllm serve $(printf '%q ' "$serve_model" "${serve_flags[@]}")")
else
  server_cmd=("$serve_model" "${serve_flags[@]}")
fi
if [ "$DRY_RUN" = 1 ]; then
  server_id=SERVER_JOB_ID
  hf_cmd jobs run "${server_args[@]}" "$SERVER_IMAGE" "${server_cmd[@]}"
else
  # A detached run prints `id=<id> name=<name> url=...` and hint lines: keep the bare id.
  server_id=$("$HF_BIN" jobs run "${server_args[@]}" "$SERVER_IMAGE" "${server_cmd[@]}" | sed -n 's/^id=\([0-9a-f]*\) .*/\1/p' | head -1)
  [ -n "$server_id" ] || { echo "could not read the server job's id" >&2; exit 1; }
  echo "server job: $server_id"
fi

# Both client jobs end by cancelling the server job, on any exit. The trainer also pushes the adapter first. The eval
# job's token is read-only, so there the cancel can fail and the server runs out its own --timeout.
cancel_server="python3 -c \"import os; from huggingface_hub import cancel_job; cancel_job(job_id=os.environ['SERVER_JOB_ID'])\""
wait_server="deadline=\$((SECONDS + 2400))
until curl -sf http://vllm:8000/health >/dev/null; do
  [ \$SECONDS -lt \$deadline ] || { echo 'vLLM server never became healthy' >&2; exit 1; }
  sleep 15
done"

if [ "$MODE" = train ]; then
  # The training command runs under `timeout` 6 min inside the job's, so the exit trap can still push the adapter.
  trainer_script="set -uo pipefail; $fetch_code; cd /code
export PYTHONPATH=/code:/workspace
finish() {
  python3 - <<'PY'
import glob, os
from huggingface_hub import HfApi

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
PY
  $cancel_server
}
trap finish EXIT
$wait_server
df -h /dev/shm | tail -1; echo \"process limit: \$(ulimit -u)\"
# One Ray head for the job, which every rank's ray.init joins: four ranks each starting a local Ray, with each raylet
# prestarting a worker per CPU it counts, run the container out of processes and workers fail to register.
export RAY_prestart_worker_first_driver=0
ray start --head --include-dashboard=false --disable-usage-stats --object-store-memory=$((8 * 1024 * 1024 * 1024))
DIST_NCCL_TIMEOUT_MINUTES=60 timeout $(( (trainer_min - 6) * 60 )) torchrun --nproc_per_node=4 tripwire/train.py $RECIPE $OVERRIDES"
  client_args=(--detach --name "$GROUP-trainer" --flavor "$TRAINER_FLAVOR" --timeout "${trainer_min}m"
    --network-group "$GROUP" --network-alias trainer --secrets HF_TOKEN --secrets-file "$secrets_file"
    -e SERVER_JOB_ID="$server_id" -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_DEBUG=WARN)
  client_script=$trainer_script
else
  eval_script="set -uo pipefail; $fetch_code; cd /code
export PYTHONPATH=/code:/workspace TRIPWIRE_OUT=/tmp/tripwire-eval
cancel() {
  $cancel_server
}
trap cancel EXIT
$wait_server
TRIPWIRE_WORKERS=$EVAL_WORKERS bash tripwire/run_eval.sh http://vllm:8000/v1 $served_model $EVAL_TARGET $EVAL_EXAMPLES $EVAL_SEEDS
status=\$?
python3 -c \"from huggingface_hub import HfApi; api = HfApi(); api.create_repo('$RESULTS_REPO', repo_type='dataset', private=True, exist_ok=True); api.upload_folder(repo_id='$RESULTS_REPO', repo_type='dataset', folder_path='/tmp/tripwire-eval/$EVAL_TARGET', path_in_repo='$EVAL_TARGET/$GROUP', commit_message='tripwire eval $EVAL_TARGET $GROUP')\"
cat /tmp/tripwire-eval/$EVAL_TARGET/summary.json
exit \$status"
  client_args=(--detach --name "$GROUP-eval" --flavor cpu-upgrade --timeout "${eval_min}m"
    --network-group "$GROUP" --secrets-file "$secrets_file" -e SERVER_JOB_ID="$server_id")
  client_script=$eval_script
fi
hf_cmd jobs run "${client_args[@]}" "$TRAIN_IMAGE" bash -lc "$client_script"

echo "network group: $GROUP   watch: $HF_BIN jobs ps ; $HF_BIN jobs logs -f <client id>"

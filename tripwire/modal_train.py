"""Tripwire's training and eval runs on Modal, each in one container: the image's patched vLLM 0.32.0 beside the
trainer or the eval, weight sync over localhost. Every training attempt gets its own directory on the ``tripwire``
Volume; the final adapter goes to a private model repo, logs, gate verdicts and eval results to a private dataset.

    modal secret create tripwire --from-json <file with DAYTONA_API_KEY and HF_TOKEN>
    modal run tripwire/modal_train.py::probe             # 2 H200s: the served gate's scale, on twin servers
    modal run --detach tripwire/modal_train.py::train [--resume]
    modal run --detach tripwire/modal_train.py::evaluate [--seeds "0 1 2"]"""

import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from tripwire.modal_image import VENV, VLLM_ENV, image

MODEL = "google/gemma-4-26B-A4B-it"
RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-modal.yaml"
EVAL_RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
ADAPTER_REPO = "subratomandalme/gemma4-tripwire-lora-v2"
OLD_MERGED_REPO = "subratomandalme/gemma4-tripwire-merged"  # the Hugging Face run's adapter, merged
RESULTS_REPO = "subratomandalme/tripwire-evals"
RUN = "tripwire-modal-v2"
VOLUME_ROOT = Path("/vol")
CODE = Path("/code")
URL = "http://127.0.0.1:8000"
TRAINED_URL = "http://127.0.0.1:8001"
SERVED_NAME = "tripwire"
GPU_RATE_USD = 4.99  # Modal's H200 rate per GPU-hour
TRAIN_TIMEOUT_S = int(4.75 * 3600)
# The trainer is stopped this long before Modal's timeout, so the newest checkpoint is still pushed.
PUSH_MARGIN_S = 25 * 60
# Gates, by the checkpoint they read. At step 4 the cumulative learning rate equals the whole Hugging Face run's, whose
# delta the bf16 fold kept 37% of, so only the served policy's shift is required; by step 16 it is about 6x that
# run's, where the fold keeps most of the delta, and keeping under MIN_KEPT_AT_16 means the update did not grow.
SERVED_GATE_STEP = 4
FOLD_GATE_STEP = 16
MIN_KEPT_AT_16 = 0.6

volume = modal.Volume.from_name("tripwire", create_if_missing=True)
secret = modal.Secret.from_name("tripwire")
code_image = (
    image.env({"PYTHONPATH": str(CODE)})
    .add_local_dir("tripwire", str(CODE / "tripwire"), ignore=["**/__pycache__", "tests"])
    .add_local_dir("examples/grpo/environmental/tripwire", str(CODE / "examples/grpo/environmental/tripwire"))
    .add_local_file(TEMPLATE, str(CODE / TEMPLATE))
)
app = modal.App("tripwire", image=code_image)
LOCAL_ENV = {
    "HF_HOME": "/tmp/hf",
    "HF_DATASETS_CACHE": "/tmp/hf/datasets",
    "TMPDIR": "/tmp/halo",
    "HALO_DATA_ROOT": "/tmp/halo",
}


def _serve_flags(port: int, extra: list[str]) -> list[str]:
    """launch_hf.sh's server flags: the recipe header's plus the load-bearing ones of docker-compose.vllm.yml."""
    return [
        "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.85", "--max-model-len", "65536", "--dtype", "auto",
        "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--chat-template", str(CODE / TEMPLATE), *extra,
    ]  # fmt: skip


def _trainer_env() -> dict[str, str]:
    """The trainer's environment: the container's own, with none of vLLM's virtualenv paths."""
    env = {key: value for key, value in os.environ.items() if key not in VLLM_ENV}
    return {**env, **LOCAL_ENV, "PYTHONPATH": f"{CODE}:/workspace"}


def _python(code: str) -> None:
    subprocess.run(["python3", "-c", code], env=_trainer_env(), cwd=CODE, check=True)


def _gate(action: str, out: Path, *flags: str) -> bool:
    command = ["python3", "-m", "tripwire.update_gate", action, "--model", MODEL, "--out", str(out), *flags]
    result = subprocess.run(command, env=_trainer_env(), cwd=CODE, capture_output=True, text=True)
    print(f"gate {action}: {result.stdout.strip() or result.stderr[-3000:]}")
    return result.returncode == 0


def _start_server(gpu: int, log: Path, weights: str = MODEL, port: int = 8000) -> subprocess.Popen:
    """vLLM serving ``weights`` on one GPU; trained weights are served under ``SERVED_NAME``."""
    env = {**os.environ, **LOCAL_ENV, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
    name = [] if weights == MODEL else ["--served-model-name", SERVED_NAME]
    command = [f"{VENV}/bin/vllm", "serve", weights, *_serve_flags(port, name)]
    return subprocess.Popen(command, env=env, stdout=log.open("a"), stderr=subprocess.STDOUT)


def _wait_ready(server: subprocess.Popen, url: str = URL, timeout_s: int = 1800) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before it was ready: read its log on the Volume")
        if subprocess.run(["curl", "-sf", f"{url}/health"], capture_output=True).returncode == 0:
            return
        time.sleep(10)
    raise TimeoutError(f"vLLM was not ready within {timeout_s} s")


def _download(repo: str, local_dir: Path | None = None) -> None:
    target = f", local_dir='{local_dir}'" if local_dir else ""
    _python(f"from huggingface_hub import snapshot_download; snapshot_download('{repo}'{target})")


def _attempt_dir(resume: bool) -> Path:
    """A new directory per attempt, so no attempt reads another's checkpoints, gate verdicts or logs; ``resume`` takes
    the newest one."""
    runs = VOLUME_ROOT / "runs" / RUN
    if resume:
        attempts = sorted(runs.glob("attempt-*"))
        if not attempts:
            raise FileNotFoundError(f"--resume found no attempt under {runs}")
        return attempts[-1]
    attempt = runs / f"attempt-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    attempt.mkdir(parents=True)
    return attempt


def _newest_checkpoint(output_dir: Path) -> Path | None:
    done = [d for d in output_dir.glob("checkpoint-*") if (d / "adapter_model.safetensors").exists()]
    return max(done, key=lambda d: int(d.name.rsplit("-", 1)[1]), default=None)


def _push(attempt: Path) -> None:
    """Pushes the attempt's newest checkpoint adapter to ``ADAPTER_REPO`` and its logs and verdicts to
    ``RESULTS_REPO``. Logs stay out of the model repo, which goes public."""
    checkpoint = _newest_checkpoint(attempt / "checkpoints")
    logs = f"modal/{RUN}/{attempt.name}"
    code = f"""
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(repo_id='{RESULTS_REPO}', repo_type='dataset', folder_path='{attempt}', path_in_repo='{logs}',
                  allow_patterns=['*.log', '*.json'])
if {str(checkpoint)!r} != 'None':
    api.create_repo('{ADAPTER_REPO}', private=True, exist_ok=True)
    api.upload_folder(repo_id='{ADAPTER_REPO}', folder_path='{checkpoint}',
                      allow_patterns=['adapter_*', 'tokenizer*', 'chat_template.jinja', 'special_tokens_map.json'],
                      commit_message='{attempt.name} {checkpoint.name if checkpoint else ""}')
print('pushed', {str(checkpoint)!r}, 'and the logs of {attempt.name}')
"""
    _python(code)


@app.function(gpu="H200:2", cpu=8.0, memory=64 * 1024, secrets=[secret], timeout=3600)
def probe() -> None:
    """Serves the base model and the Hugging Face run's merged adapter side by side, as the eval does, and measures
    each server's repeat noise and the merged model's shift from the base: the scale the served gate reads."""
    out = Path("/tmp/probe")
    out.mkdir()
    _download(MODEL)
    _download(OLD_MERGED_REPO)
    servers = [_start_server(0, out / "base.log"), _start_server(1, out / "trained.log", OLD_MERGED_REPO, 8001)]
    try:
        _wait_ready(servers[0])
        _wait_ready(servers[1], TRAINED_URL)
        _gate("reference", out / "reference.json", "--url", URL)
        _gate("served", out / "base.json", "--url", URL, "--reference", str(out / "reference.json"))
        _gate("served", out / "trained.json", "--url", TRAINED_URL, "--model_name", SERVED_NAME,
              "--reference", str(out / "reference.json"))  # fmt: skip
    finally:
        for server in servers:
            server.terminate()


@app.function(gpu="H200:5", cpu=32.0, memory=256 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=TRAIN_TIMEOUT_S)  # fmt: skip
def train(resume: bool = False) -> None:
    """Trains on GPUs 0-3 against vLLM on GPU 4. Stops on a failed gate or ``PUSH_MARGIN_S`` before the timeout, and
    pushes the newest checkpoint on every exit. The timeout caps spend near $135 (5 H200s, 32 cores, 256 GiB)."""
    started = time.monotonic()
    attempt = _attempt_dir(resume)
    output_dir = attempt / "checkpoints"
    print(f"attempt {attempt}")
    _download(MODEL)
    server = _start_server(4, attempt / "vllm.log")
    trainer = None
    try:
        _wait_ready(server)
        reference = attempt / "reference.json"
        if not reference.exists() and not _gate("reference", reference, "--url", URL):
            raise RuntimeError("could not record the base model's reference log-probs")
        env = {**_trainer_env(), "CUDA_VISIBLE_DEVICES": "0,1,2,3", "DIST_NCCL_TIMEOUT_MINUTES": "60",
               "RAY_prestart_worker_first_driver": "0"}  # fmt: skip
        subprocess.run(["ray", "start", "--head", "--include-dashboard=false", "--disable-usage-stats",
                        f"--object-store-memory={8 * 1024**3}"], env=env, check=True)  # fmt: skip
        overrides = [f"--output_dir={output_dir}"] + (["--resume_from_checkpoint=true"] if resume else [])
        trainer = subprocess.Popen(
            ["torchrun", "--nproc_per_node=4", "tripwire/train.py", RECIPE, *overrides],
            env=env, cwd=CODE, stdout=(attempt / "trainer.log").open("a"), stderr=subprocess.STDOUT,
        )  # fmt: skip
        gates = {
            SERVED_GATE_STEP: ("served", "--url", URL, "--reference", str(reference)),
            FOLD_GATE_STEP: ("fold", "--min_kept", str(MIN_KEPT_AT_16)),
        }
        last_commit = time.monotonic()
        while trainer.poll() is None:
            time.sleep(30)
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode} mid-run: read vllm.log on the Volume")
            for step, (action, *flags) in gates.items():
                checkpoint = output_dir / f"checkpoint-{step}"
                verdict = attempt / f"gate-{action}-{step}.json"
                if verdict.exists() or not (checkpoint / "adapter_model.safetensors").exists():
                    continue
                if action == "fold":
                    flags = [*flags, "--adapter_dir", str(checkpoint)]
                if not _gate(action, verdict, *flags):
                    raise RuntimeError(f"the {action} gate failed at step {step}: read {verdict.name}")
            if time.monotonic() - started > TRAIN_TIMEOUT_S - PUSH_MARGIN_S:
                print("stopping the trainer before Modal's timeout; the newest checkpoint is the run's adapter")
                break
            if time.monotonic() - last_commit > 600:
                volume.commit()
                last_commit = time.monotonic()
        else:
            if trainer.returncode != 0:
                raise RuntimeError(f"the trainer exited with {trainer.returncode}: read trainer.log on the Volume")
    finally:
        for process in (trainer, server):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=120)
        volume.commit()
        _push(attempt)
        hours = (time.monotonic() - started) / 3600
        print(f"container time {hours:.2f} h, about ${5 * GPU_RATE_USD * hours:.0f} of GPU")


@app.function(gpu="H200:2", cpu=16.0, memory=160 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=6 * 3600)  # fmt: skip
def evaluate(seeds: str = "0 1 2", workers: int = 16) -> None:
    """Scores the base model and the trained adapter side by side on the test split, under the Hugging Face run's eval
    contract (the daytona recipe): twin servers of one image, the adapter merged into bf16 as the Hugging Face eval
    did, since vLLM's unmerged LoRA path misapplies a Gemma 4 adapter."""
    eval_dir = VOLUME_ROOT / "evals" / RUN
    eval_dir.mkdir(parents=True, exist_ok=True)
    _download(MODEL)
    adapter, merged = Path("/tmp/adapter"), Path("/tmp/merged")
    _download(ADAPTER_REPO, adapter)
    merge = ["python3", "/workspace/scripts/after_training/merge_peft_adapters.py",
             "--adapter_dir", str(adapter), "--output_dir", str(merged)]  # fmt: skip
    subprocess.run(merge, env={**_trainer_env(), "CUDA_VISIBLE_DEVICES": ""}, cwd=CODE, check=True)
    # The merged directory takes the base's tokenizer and processor files it lacks, as launch_hf.sh's merge job does.
    _python(f"""
import os, shutil
from huggingface_hub import snapshot_download
base = snapshot_download('{MODEL}', ignore_patterns=['*.safetensors', '*.bin', '*.gguf', '*.pt'])
for root, _, names in os.walk(base):
    for name in names:
        dst = os.path.join('{merged}', os.path.relpath(os.path.join(root, name), base))
        if not os.path.exists(dst) and not name.startswith('.'):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(os.path.join(root, name), dst)
""")
    servers = [_start_server(0, eval_dir / "base.log"), _start_server(1, eval_dir / "trained.log", str(merged), 8001)]
    try:
        _wait_ready(servers[0])
        _wait_ready(servers[1], TRAINED_URL)
        _gate("reference", eval_dir / "reference.json", "--url", URL)
        if not _gate("served", eval_dir / "served.json", "--url", TRAINED_URL, "--model_name", SERVED_NAME,
                     "--reference", str(eval_dir / "reference.json")):  # fmt: skip
            raise RuntimeError("the merged adapter scores like the base model: read served.json")
        env = {**_trainer_env(), "TRIPWIRE_WORKERS": str(workers), "TRIPWIRE_OUT": str(eval_dir),
               "TRIPWIRE_RECIPE": EVAL_RECIPE}  # fmt: skip
        targets = (("base", URL, MODEL), ("adapter", TRAINED_URL, SERVED_NAME))
        evals = {
            label: subprocess.Popen(["bash", "tripwire/run_eval.sh", f"{url}/v1", name, label, "0", *seeds.split()],
                                    env=env, cwd=CODE, stdout=(eval_dir / f"{label}.log").open("a"),
                                    stderr=subprocess.STDOUT)  # fmt: skip
            for label, url, name in targets
        }
        codes = {label: process.wait() for label, process in evals.items()}
        failed = {label: rc for label, rc in codes.items() if rc != 0}
        if failed:
            raise RuntimeError(f"run_eval.sh failed: {failed}; read <label>.log on the Volume")
    finally:
        for server in servers:
            server.terminate()
        volume.commit()
        _python(f"from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='{RESULTS_REPO}', "
                f"repo_type='dataset', folder_path='{eval_dir}', path_in_repo='modal/{RUN}/eval')")  # fmt: skip

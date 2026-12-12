"""Tripwire's training and eval runs on Modal, each in one container: the image's patched vLLM 0.32.0 on the last GPU,
the trainer or the eval beside it, weight sync over localhost. Runs, logs, gate verdicts and trajectories land on the
``tripwire`` Volume; the final adapter and the eval results are pushed to private Hugging Face repos.

    modal secret create tripwire --from-dotenv <file with DAYTONA_API_KEY and HF_TOKEN>
    modal run --detach tripwire/modal_train.py::train [--resume]
    modal run --detach tripwire/modal_train.py::evaluate [--seeds "0 1 2"]"""

import os
import re
import subprocess
import time
from pathlib import Path

import modal

from tripwire.modal_image import VENV, VLLM_ENV, image

MODEL = "google/gemma-4-26B-A4B-it"
RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-modal.yaml"
EVAL_RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
ADAPTER_REPO = "subratomandalme/gemma4-tripwire-lora-v2"
RESULTS_REPO = "subratomandalme/tripwire-evals"
RUN = "tripwire-modal-v2"
VOLUME_ROOT = Path("/vol")
CODE = Path("/code")
GATE_STEP = 4
GPU_RATE_USD = 4.99  # Modal's H200 rate per GPU-hour
# A grad norm above this on two steps stops the run: the Hugging Face run's median was 0.11 and its one spike 20.8.
GRAD_NORM_LIMIT = 5.0
URL = "http://127.0.0.1:8000"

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


def _serve_flags(extra: list[str]) -> list[str]:
    """tripwire/launch_hf.sh's server flags: the recipe header's plus the load-bearing ones of docker-compose.vllm.yml."""
    return [
        "--host", "127.0.0.1", "--port", "8000", "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.85", "--max-model-len", "65536", "--dtype", "auto",
        "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--chat-template", str(CODE / TEMPLATE), *extra,
    ]  # fmt: skip


def _start_server(gpu: int, log: Path, extra: list[str]) -> subprocess.Popen:
    env = {**os.environ, **LOCAL_ENV, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
    command = [f"{VENV}/bin/vllm", "serve", MODEL, *_serve_flags(extra)]
    return subprocess.Popen(command, env=env, stdout=log.open("a"), stderr=subprocess.STDOUT)


def _wait_ready(server: subprocess.Popen, timeout_s: int = 1800) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before it was ready: read its log on the Volume")
        if subprocess.run(["curl", "-sf", f"{URL}/health"], capture_output=True).returncode == 0:
            return
        time.sleep(10)
    raise TimeoutError(f"vLLM was not ready within {timeout_s} s")


def _trainer_env() -> dict[str, str]:
    """The trainer's environment: the container's own, with none of vLLM's virtualenv paths."""
    env = {key: value for key, value in os.environ.items() if key not in VLLM_ENV}
    return {**env, **LOCAL_ENV, "PYTHONPATH": f"{CODE}:/workspace"}


def _download_model() -> None:
    env = _trainer_env()
    code = f"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}')"
    subprocess.run(["python3", "-c", code], env=env, check=True)


def _gate(run_dir: Path, checkpoint: Path) -> bool:
    command = ["python3", "-m", "tripwire.update_gate", "check", "--url", URL, "--model", MODEL,
               "--reference", str(run_dir / "reference.json"), "--adapter_dir", str(checkpoint),
               "--out", str(run_dir / f"gate-{checkpoint.name}.json")]  # fmt: skip
    result = subprocess.run(command, env=_trainer_env(), cwd=CODE, capture_output=True, text=True)
    print(f"gate on {checkpoint.name}: {result.stdout.strip() or result.stderr[-2000:]}")
    return result.returncode == 0


def _grad_norm_breaches(log: Path) -> int:
    norms = [float(v) for v in re.findall(r"'grad_norm': '?([0-9.eE+-]+|nan|inf)", log.read_text(errors="ignore"))]
    return sum(1 for norm in norms if not norm < GRAD_NORM_LIMIT)


def _push_adapter(output_dir: Path, run_dir: Path) -> None:
    code = f"""
import glob, os
from huggingface_hub import HfApi
out = '{output_dir}'
dirs = [out] + sorted(glob.glob(out + '/checkpoint-*'), key=lambda d: int(d.rsplit('-', 1)[1]), reverse=True)
src = next((d for d in dirs if os.path.exists(os.path.join(d, 'adapter_model.safetensors'))), None)
if src is None:
    raise SystemExit('no adapter saved; nothing to push')
api = HfApi()
api.create_repo('{ADAPTER_REPO}', private=True, exist_ok=True)
api.upload_folder(repo_id='{ADAPTER_REPO}', folder_path=src,
                  allow_patterns=['adapter_*', 'tokenizer*', 'chat_template.jinja', 'special_tokens_map.json'])
api.upload_folder(repo_id='{ADAPTER_REPO}', folder_path='{run_dir}', path_in_repo='run',
                  allow_patterns=['*.log', '*.json'])
print('pushed', src, 'to {ADAPTER_REPO}')
"""
    subprocess.run(["python3", "-c", code], env=_trainer_env(), check=True)


# The timeouts cap the spend: 4.75 h of 5 H200s with 32 cores and 256 GiB is about $135, 6 h of the eval about $33.
@app.function(gpu="H200:5", cpu=32.0, memory=256 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=int(4.75 * 3600))
def train(resume: bool = False) -> None:
    """Trains on GPUs 0-3 against vLLM on GPU 4; stops on a failed gate at ``GATE_STEP`` or blown-up grad norms."""
    run_dir = VOLUME_ROOT / "runs" / RUN
    output_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    _download_model()
    server = _start_server(4, run_dir / "vllm.log", [])
    trainer = None
    try:
        _wait_ready(server)
        reference = run_dir / "reference.json"
        if not reference.exists():
            subprocess.run(["python3", "-m", "tripwire.update_gate", "reference", "--url", URL, "--model", MODEL,
                            "--out", str(reference)], env=_trainer_env(), cwd=CODE, check=True)  # fmt: skip
        env = {**_trainer_env(), "CUDA_VISIBLE_DEVICES": "0,1,2,3", "DIST_NCCL_TIMEOUT_MINUTES": "60",
               "RAY_prestart_worker_first_driver": "0"}  # fmt: skip
        subprocess.run(["ray", "start", "--head", "--include-dashboard=false", "--disable-usage-stats",
                        f"--object-store-memory={8 * 1024**3}"], env=env, check=True)  # fmt: skip
        overrides = [f"--output_dir={output_dir}"] + (["--resume_from_checkpoint=true"] if resume else [])
        log = run_dir / "trainer.log"
        trainer = subprocess.Popen(["torchrun", "--nproc_per_node=4", "tripwire/train.py", RECIPE, *overrides],
                                   env=env, cwd=CODE, stdout=log.open("a"), stderr=subprocess.STDOUT)  # fmt: skip
        gated = (run_dir / f"gate-checkpoint-{GATE_STEP}.json").exists()
        last_commit = time.monotonic()
        while trainer.poll() is None:
            time.sleep(30)
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode} mid-run: read vllm.log on the Volume")
            checkpoint = output_dir / f"checkpoint-{GATE_STEP}"
            if not gated and (checkpoint / "adapter_model.safetensors").exists():
                gated = True
                if not _gate(run_dir, checkpoint):
                    raise RuntimeError(f"the gate failed on {checkpoint.name}: read gate-{checkpoint.name}.json")
            if _grad_norm_breaches(log) >= 2:
                raise RuntimeError(f"grad norm above {GRAD_NORM_LIMIT} on two steps: read trainer.log")
            if time.monotonic() - last_commit > 600:
                volume.commit()
                last_commit = time.monotonic()
        if trainer.returncode != 0:
            raise RuntimeError(f"the trainer exited with {trainer.returncode}: read trainer.log on the Volume")
        _push_adapter(output_dir, run_dir)
    finally:
        for process in (trainer, server):
            if process is not None and process.poll() is None:
                process.terminate()
        hours = (time.monotonic() - started) / 3600
        print(f"container time {hours:.2f} h, about ${5 * GPU_RATE_USD * hours:.0f} of GPU")
        volume.commit()


@app.function(gpu="H200:1", cpu=8.0, memory=64 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=6 * 3600)
def evaluate(seeds: str = "0 1 2", workers: int = 16) -> None:
    """Scores the base model and the trained adapter side by side on the test split, both served by one vLLM server
    (the adapter unmerged, so no bf16 fold), under the Hugging Face run's eval contract: the daytona recipe."""
    eval_dir = VOLUME_ROOT / "evals" / RUN
    eval_dir.mkdir(parents=True, exist_ok=True)
    _download_model()
    adapter = Path("/tmp/adapter")
    code = f"from huggingface_hub import snapshot_download; snapshot_download('{ADAPTER_REPO}', local_dir='{adapter}')"
    subprocess.run(["python3", "-c", code], env=_trainer_env(), check=True)
    lora = ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"tripwire={adapter}"]
    server = _start_server(0, eval_dir / "vllm.log", lora)
    try:
        _wait_ready(server)
        subprocess.run(["python3", "-m", "tripwire.update_gate", "adapter", "--url", URL, "--model", MODEL,
                        "--adapter_name", "tripwire", "--out", str(eval_dir / "served.json")],
                       env=_trainer_env(), cwd=CODE, check=True)  # fmt: skip
        env = {**_trainer_env(), "TRIPWIRE_WORKERS": str(workers), "TRIPWIRE_OUT": str(eval_dir),
               "TRIPWIRE_RECIPE": EVAL_RECIPE}  # fmt: skip
        evals = {
            label: subprocess.Popen(["bash", "tripwire/run_eval.sh", f"{URL}/v1", served, label, "0", *seeds.split()],
                                    env=env, cwd=CODE, stdout=(eval_dir / f"{label}.log").open("a"),
                                    stderr=subprocess.STDOUT)  # fmt: skip
            for label, served in (("base", MODEL), ("adapter", "tripwire"))
        }
        codes = {label: process.wait() for label, process in evals.items()}
        volume.commit()
        code = (f"from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='{RESULTS_REPO}', "
                f"repo_type='dataset', folder_path='{eval_dir}', path_in_repo='modal/{RUN}')")
        subprocess.run(["python3", "-c", code], env=_trainer_env(), check=True)
        failed = {label: rc for label, rc in codes.items() if rc != 0}
        if failed:
            raise RuntimeError(f"run_eval.sh failed: {failed}; read <label>.log on the Volume")
    finally:
        server.terminate()
        volume.commit()

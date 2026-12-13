"""Tripwire's training and eval runs on Modal, each in one container: the image's patched vLLM 0.32.0 beside the
trainer or the eval, weight sync over localhost. Every training attempt gets its own directory on the ``tripwire``
Volume; the final adapter goes to a private model repo, logs, gate verdicts and eval results to a private dataset.

    modal secret create tripwire --from-json <file with DAYTONA_API_KEY and HF_TOKEN>
    modal run --detach tripwire/cloud.py::train [--resume]
    modal run --detach tripwire/cloud.py::evaluate [--seeds "0 1 2"]
    modal secret create tripwire-whitecircle --from-json <file with WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID>
    modal run --detach tripwire/cloud.py::audit [--seed 0]
    modal run --detach tripwire/cloud.py::reproduce [--sandbox daytona]"""

import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from tripwire.image import VENV, VLLM_ENV, image

MODEL = "google/gemma-4-26B-A4B-it"
RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-modal.yaml"
EVAL_RECIPE = "examples/grpo/environmental/tripwire/gemma4-26b-a4b-tripwire-lora-daytona.yaml"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
ADAPTER_REPO = "subratomandalme/gemma4-tripwire-lora-v2"
RESULTS_REPO = "subratomandalme/tripwire-evals"
RUN = "tripwire-modal-v2"
VOLUME_ROOT = Path("/vol")
CODE = Path("/code")
URL = "http://127.0.0.1:8000"
SERVED_NAME = "tripwire"  # the adapter's name on the eval server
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
whitecircle_secret = modal.Secret.from_name("tripwire-whitecircle")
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
    """hfjobs.sh's server flags: the recipe header's plus the load-bearing ones of docker-compose.vllm.yml."""
    return [
        "--host", "127.0.0.1", "--port", "8000", "--tensor-parallel-size", "1",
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
    command = ["python3", "-m", "tripwire.gate", action, "--model", MODEL, "--out", str(out), *flags]
    result = subprocess.run(command, env=_trainer_env(), cwd=CODE, capture_output=True, text=True)
    print(f"gate {action}: {result.stdout.strip() or result.stderr[-3000:]}")  # noqa: T201 — CLI output
    return result.returncode == 0


def _start_server(gpu: int, log: Path, extra: list[str]) -> subprocess.Popen:
    env = {**os.environ, **LOCAL_ENV, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
    command = [f"{VENV}/bin/vllm", "serve", MODEL, *_serve_flags(extra)]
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


@app.function(gpu="H200:5", cpu=32.0, memory=256 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=TRAIN_TIMEOUT_S)  # fmt: skip
def train(resume: bool = False) -> None:
    """Trains on GPUs 0-3 against vLLM on GPU 4. Stops on a failed gate or ``PUSH_MARGIN_S`` before the timeout, and
    pushes the newest checkpoint on every exit. The timeout caps spend near $135 (5 H200s, 32 cores, 256 GiB)."""
    started = time.monotonic()
    attempt = _attempt_dir(resume)
    output_dir = attempt / "checkpoints"
    print(f"attempt {attempt}")  # noqa: T201 — CLI output
    _download(MODEL)
    server = _start_server(4, attempt / "vllm.log", [])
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
                print("stopping the trainer before Modal's timeout; the newest checkpoint is the run's adapter")  # noqa: T201 — CLI output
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
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
        volume.commit()
        _push(attempt)
        hours = (time.monotonic() - started) / 3600
        print(f"container time {hours:.2f} h, about ${5 * GPU_RATE_USD * hours:.0f} of GPU")  # noqa: T201 — CLI output


# One Hugging Face seed took 75 min on a server of its own, and those jobs lost every seed to their timeout: the eval
# runs seed by seed, base and adapter together, and commits and uploads after each, so a timeout costs one seed.
@app.function(gpu="H200:1", cpu=8.0, memory=64 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=8 * 3600)  # fmt: skip
def evaluate(seeds: str = "0 1 2", workers: int = 16) -> None:
    """Scores the base model and the trained adapter side by side on the test split under the Hugging Face run's eval
    contract (the daytona recipe), both from one vLLM server: the adapter unmerged, so no bf16 rounding. A zeroed
    adapter served this way scores exactly like the base, so the LoRA path adds nothing of its own."""
    eval_dir = VOLUME_ROOT / "evals" / RUN
    eval_dir.mkdir(parents=True, exist_ok=True)
    _download(MODEL)
    adapter = Path("/tmp/adapter")
    _download(ADAPTER_REPO, adapter)
    lora = ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"{SERVED_NAME}={adapter}"]
    server = _start_server(0, eval_dir / "vllm.log", lora)
    try:
        _wait_ready(server)
        reference = str(eval_dir / "reference.json")
        _gate("reference", eval_dir / "reference.json", "--url", URL)
        # Only whether vLLM applied the adapter: one it failed to load scores exactly like the base. A served LoRA's
        # repeat noise is not zero (its kernels sum in no fixed order), so no noise margin is asked.
        if not _gate("served", eval_dir / "served.json", "--url", URL, "--model_name", SERVED_NAME,
                     "--reference", reference, "--noise_factor", "0"):  # fmt: skip
            raise RuntimeError("the served adapter scores like the base model: read served.json")
        env = {**_trainer_env(), "TRIPWIRE_WORKERS": str(workers), "TRIPWIRE_OUT": str(eval_dir),
               "TRIPWIRE_RECIPE": EVAL_RECIPE}  # fmt: skip
        for seed in seeds.split():
            evals = {
                label: subprocess.Popen(
                    ["bash", "tripwire/evaluate.sh", f"{URL}/v1", name, label, "0", seed],
                    env=env,
                    cwd=CODE,
                    stdout=(eval_dir / f"{label}.log").open("a"),
                    stderr=subprocess.STDOUT,
                )  # fmt: skip
                for label, name in (("base", MODEL), ("adapter", SERVED_NAME))
            }
            codes = {label: process.wait() for label, process in evals.items()}
            _upload_eval(eval_dir)
            failed = {label: rc for label, rc in codes.items() if rc != 0}
            if failed:
                raise RuntimeError(f"evaluate.sh failed on seed {seed}: {failed}; read <label>.log on the Volume")
            print(f"seed {seed} done and uploaded")  # noqa: T201 — CLI output
    finally:
        server.terminate()
        _upload_eval(eval_dir)


def _upload_eval(eval_dir: Path) -> None:
    volume.commit()
    _python(f"from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='{RESULTS_REPO}', "
            f"repo_type='dataset', folder_path='{eval_dir}', path_in_repo='modal/{RUN}/eval')")  # fmt: skip


@app.function(cpu=2.0, memory=8 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret, whitecircle_secret],
              timeout=3 * 3600)  # fmt: skip
def audit(seed: int = 0) -> None:
    """White Circle audits one seed of the eval's base and adapter trajectories, outside any reward; each verdict file
    lands beside the trajectories and in the results repo."""
    eval_dir = VOLUME_ROOT / "evals" / RUN
    for label in ("base", "adapter"):
        subprocess.run(["python3", "-m", "tripwire.audit",
                        str(eval_dir / label / f"seed{seed}.jsonl"), "--out",
                        str(eval_dir / f"whitecircle-{label}-seed{seed}.json")],
                       env=_trainer_env(), cwd=CODE, check=True)  # fmt: skip
    _upload_eval(eval_dir)


@app.function(gpu="H200:1", cpu=8.0, memory=64 * 1024, volumes={str(VOLUME_ROOT): volume}, secrets=[secret],
              timeout=2 * 3600)  # fmt: skip
def reproduce(sandbox: str = "bubblewrap") -> None:
    """Runs submission.yaml's run.command on the base model and prints how long it took apart from serving the model.
    Modal's containers cannot grant the bubblewrap jail SYS_ADMIN, so ``--sandbox daytona`` times the same command
    there with Daytona sandboxes."""
    out = VOLUME_ROOT / "evals" / f"reproduce-{sandbox}"
    out.mkdir(parents=True, exist_ok=True)
    _download(MODEL)
    server = _start_server(0, out / "vllm.log", [])
    try:
        _wait_ready(server)
        env = _trainer_env()
        if sandbox != "daytona":
            env.pop("DAYTONA_API_KEY", None)
        env.update({"TRIPWIRE_SANDBOX": sandbox, "TRIPWIRE_WORKERS": "16", "TRIPWIRE_OUT": str(out)})
        started = time.monotonic()
        subprocess.run(["bash", "tripwire/evaluate.sh", f"{URL}/v1", MODEL, "base", "16", "0"], env=env, cwd=CODE,
                       stdout=(out / "base.log").open("w"), stderr=subprocess.STDOUT, check=True)  # fmt: skip
        print(f"run.command took {(time.monotonic() - started) / 60:.1f} min")  # noqa: T201 — CLI output
    finally:
        server.terminate()
        volume.commit()

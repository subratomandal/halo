"""The Modal image Tripwire trains and evaluates in: Halo's trainer image with Halo's patched vLLM 0.32.0 beside it in
its own virtualenv, so the trainer and the rollout server share one container and form the weight-sync group over
localhost. Halo's NCCL rendezvous is IPv4 only, and Modal links separate containers over IPv6 alone.

The vLLM steps repeat Dockerfile.vllm's release build, verify checks included: a server that differs from the
image Halo pins fails the build, not the run."""

import os
import subprocess

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_VERSION = "0.32.0"
VENV = "/opt/vllm-venv"
VPY = f"{VENV}/bin/python"
# The environment every vLLM process runs with, as Dockerfile.vllm sets it. The trainer's own environment never
# carries these: /opt/vllm_patches would load vLLM's sitecustomize into the trainer.
VLLM_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_NCCL_SO_PATH": "/opt/halo-nccl/libnccl.so.2",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
}
_ENV_PREFIX = " ".join(f"{key}={value}" for key, value in VLLM_ENV.items())

image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .add_local_dir("docker", "/opt/halo-docker", copy=True)
    .add_local_file("uv.lock", "/opt/halo-docker/uv.lock", copy=True)
    .run_commands(
        f"uv venv {VENV} --python /usr/bin/python3",
        f"uv pip install --python {VPY} 'vllm=={VLLM_VERSION}'",
        # Source edits, each asserting its pre- and post-image (Dockerfile.vllm, patched-source and server-release).
        "mkdir -p /opt/halo /opt/vllm_patches /opt/halo-license",
        "cp /opt/halo-docker/engine_source_patch.py /opt/halo-docker/vllm/patches/patch_vllm_source.py /opt/halo/",
        f"{VPY} /opt/halo/patch_vllm_source.py",
        "cp /opt/halo-docker/vllm/patches/vllm_topp_split_guard_patch.py /opt/vllm_patches/",
        "cp /opt/halo-docker/vllm/patches/patch_vllm_qwen4.py /opt/halo/",
        f"{VPY} /opt/halo/patch_vllm_qwen4.py",
        "cp /opt/halo-docker/vllm/patches/patch_vllm_qsa_order.py /opt/halo-docker/vllm/verify_qsa_selection_order.py /opt/halo/",
        f"{VPY} /opt/halo/patch_vllm_qsa_order.py",
        "cp /opt/halo-docker/vllm/plugins/gpt_oss_text_tool_parser.py /opt/halo-docker/vllm/plugins/gpt_oss_reasoning_parser.py /opt/",
        # The trainer's NCCL, so the weight-sync group does not hang on a version skew.
        f"NCCL_V=$({VPY} /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock) "
        f'&& uv pip install --python {VPY} "nvidia-nccl-cu13==$NCCL_V" --no-deps',
        f'mkdir -p /opt/halo-nccl && ln -sf "$({VPY} -c "from importlib.metadata import distribution; '
        f"print(distribution('nvidia-nccl-cu13').locate_file('nvidia/nccl/lib/libnccl.so.2'))\")\" "
        f"/opt/halo-nccl/libnccl.so.2 && test -f /opt/halo-nccl/libnccl.so.2",
        # ncclUniqueId pickle shim: the trainer sends Halo's type, which vLLM unpickles as its own.
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport "
        "&& touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py "
        "/opt/nccl_compat/halo/weight_sync/transport/__init__.py "
        "&& echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' "
        "> /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
        "cd /opt/halo-docker/vllm/patches && cp vllm_layerwise_reload_patch.py vllm_weight_transfer_reinit_patch.py "
        "vllm_reasoning_forced_end_patch.py vllm_thinking_budget_completion_patch.py vllm_image_identity_patch.py "
        "sitecustomize.py /opt/vllm_patches/",
        # Dockerfile.vllm's checks, run on this virtualenv's vLLM.
        f"{_ENV_PREFIX} {VPY} /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock --verify",
        f"{_ENV_PREFIX} {VPY} /opt/halo-docker/vllm/parity/check.py /opt/halo-docker/vllm/parity",
        f"{_ENV_PREFIX} {VPY} /opt/halo-docker/vllm/verify_image.py release {VLLM_VERSION}",
        f"cd /tmp && {_ENV_PREFIX} CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 "
        f"{VPY} /opt/halo-docker/vllm/patches/verify_topp_split_guard.py",
    )
)

app = modal.App("tripwire-image")


@app.function(image=image, timeout=600)
def identity() -> str:
    """The identity row the trainer's preflight reads from /server_info, as this image's vLLM declares it."""
    env = {**os.environ, **VLLM_ENV}
    code = "import sitecustomize, vllm.envs as e; print(e.environment_variables['VLLM_HALO_PATCHES']())"
    return subprocess.run([VPY, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()


@app.local_entrypoint()
def main() -> None:
    print(identity.remote())  # noqa: T201 — CLI output

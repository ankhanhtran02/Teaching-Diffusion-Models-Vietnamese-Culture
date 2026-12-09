#!/usr/bin/env bash
# Run a command in the project container with the GPU, the repo and the Hugging Face
# cache mounted. With no arguments it opens a bash shell.
#
#   scripts/docker_run.sh python -m vncult.envcheck
#   scripts/docker_run.sh                      # interactive shell
#
# Environment overrides: VNCULT_IMAGE (default vncult:latest), HF_HOME (host cache dir).
# Passed through when set: HF_TOKEN, HF_HUB_DISABLE_XET, VNCULT_WIKIMEDIA_CONTACT and the
# guard settings VNCULT_GPU_POLICY, VNCULT_GPU_WAIT_MIN, VNCULT_MIN_FREE_DISK_GB.
set -euo pipefail

IMAGE="${VNCULT_IMAGE:-vncult:latest}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HOST_HF_CACHE"

tty_flags=()
if [ -t 0 ] && [ -t 1 ]; then
  tty_flags=(-it)
fi

# --user keeps files written to the repo (reports, checkpoints) owned by you, not root.
# --ipc=host and the ulimits are NVIDIA's recommended flags for PyTorch containers.
exec docker run --rm ${tty_flags[@]+"${tty_flags[@]}"} \
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e HF_HOME=/hf_cache -e HF_TOKEN -e HF_HUB_DISABLE_XET \
  -e VNCULT_WIKIMEDIA_CONTACT -e VNCULT_GPU_POLICY -e VNCULT_GPU_WAIT_MIN \
  -e VNCULT_MIN_FREE_DISK_GB \
  -v "$REPO_DIR":/workspace/vncult \
  -v "$HOST_HF_CACHE":/hf_cache \
  -w /workspace/vncult \
  "$IMAGE" "$@"

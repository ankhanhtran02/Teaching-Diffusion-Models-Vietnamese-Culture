#!/usr/bin/env bash
# Copy this repo from WSL to the Windows side, so it can run natively on Windows with an
# Intel Arc GPU (see scripts/setup_windows_xpu.ps1). Code is edited in WSL and this copy is
# overwritten on every sync: don't edit files on the Windows side.
#
#   scripts/sync_to_windows.sh            # to %USERPROFILE%\Coding\<repo name>
#   scripts/sync_to_windows.sh /mnt/d/vncult
#
# The Windows copy's own .venv, outputs/ and generated reports are left alone.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ge 1 ]]; then
  dest="$1"
else
  win_home="$(cd /mnt/c && cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')"
  dest="$(wslpath "$win_home")/Coding/$(basename "$repo")"
fi
mkdir -p "$dest"

# -rlt rather than -a: the Windows drive can't store Linux owners and permissions.
# Excluded paths are also protected from --delete, so the Windows side keeps them.
rsync -rlt --delete \
  --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude '*.egg-info/' \
  --exclude '.pytest_cache/' --exclude '.ruff_cache/' --exclude '.ipynb_checkpoints/' \
  --exclude 'data/' --exclude 'outputs/' --exclude 'runs/' --exclude 'wandb/' \
  --exclude 'reports/figures/' --exclude 'reports/env/' \
  --exclude '*.safetensors' --exclude '*.ckpt' --exclude '.env' \
  "$repo/" "$dest/"

echo "Synced to $dest ($(wslpath -w "$dest"))"

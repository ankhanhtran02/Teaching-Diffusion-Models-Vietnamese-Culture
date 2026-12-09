#!/usr/bin/env bash
# Set up this machine and run Phase 1 (failure gallery) and Phase 2 (dataset pipeline).
# Written for the NVIDIA GB10 (aarch64, CUDA 13 driver); it also works on any Linux machine
# with an NVIDIA GPU and a driver for CUDA 13 (version 580 or newer).
#
#   scripts/run_gb10.sh --smoke       # first: 1 render + a 24-image dataset, with timings
#   scripts/run_gb10.sh               # the full run of both phases
#   scripts/run_gb10.sh --phases 2    # one phase only
#   scripts/docker_run.sh scripts/run_gb10.sh --no-setup   # inside the project container
#
# Set VNCULT_WIKIMEDIA_CONTACT first (see the README): fetching is about 5x faster with it.
#
# Steps. Each is safe to rerun: finished work is kept, so a rerun resumes.
#   1 setup    .venv with PyTorch for CUDA 13 and the project (skipped with --no-setup)
#   2 checks   GPU environment (vncult.envcheck); Wikimedia contact, disk space, GPU use
#              (vncult.preflight check)
#   3 models   download every model the phases need (vncult.preflight prefetch)
#   4 Phase 1  render the prompt set, build the gallery. Phase 2's fetch runs alongside it,
#              since it uses the network but not the GPU (--no-overlap turns that off)
#   5 Phase 2  dedupe, filter, caption, split, datasheet
#
# Competing GPU use and low disk space (details in src/vncult/resources.py):
#   - Before loading a model, a step waits up to --gpu-wait minutes for the GPU memory it
#     needs, then stops with exit 75. Running out of GPU memory mid-run is retried in place.
#     The kernel's out-of-memory killer ends a step with exit 137 (CPU and GPU share memory
#     on the GB10). After a 75 or 137 this script waits --retry-wait seconds and reruns the
#     phase, up to --retries times; the phase resumes where it stopped.
#   - Every step stops before a disk falls below --min-free-gb free, with exit 74. This
#     script then stops, shows what uses the space, and says how to resume.
#   - A lock file stops a second copy of this script from running in the same repo.
#
# Options:
#   --phases 1|2|1,2   phases to run (default 1,2)
#   --smoke            small run: 1 render, 4 images per concept in data/smoke
#   --no-setup         use the python3 on PATH as is (for the container)
#   --no-overlap       run Phase 2's fetch after Phase 1 instead of alongside it
#   --gpu-policy P     wait (default), exclusive, fail or ignore (see resources.py)
#   --gpu-wait MIN     minutes a step waits for GPU memory (default 60)
#   --retries N        reruns after a GPU failure or an out-of-memory kill (default 2)
#   --retry-wait SEC   pause before a rerun (default 120)
#   --min-free-gb N    free space every disk keeps (default 2)
#   --torch-index URL  PyTorch wheel index (default https://download.pytorch.org/whl/cu130)
#
# Logs: logs/run_<time>.log (everything), logs/fetch_<time>.log (the background fetch).
# Exit status: 0 when every phase finished; otherwise the first failure's code.

set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

EXIT_NO_DISK=74
EXIT_GPU_BUSY=75
EXIT_KILLED=137

PHASES="1,2"
SMOKE=0
SETUP=1
OVERLAP=1
GPU_POLICY="${VNCULT_GPU_POLICY:-wait}"
GPU_WAIT="${VNCULT_GPU_WAIT_MIN:-60}"
RETRIES=2
RETRY_WAIT=120
MIN_FREE_GB="${VNCULT_MIN_FREE_DISK_GB:-2}"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
SETUP_FREE_GB=12  # PyTorch with its CUDA libraries, and the project's dependencies

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
die() { printf '[run] error: %s\n' "$1" >&2; exit "${2:-1}"; }

while (($#)); do
  case $1 in
    --phases|--gpu-policy|--gpu-wait|--retries|--retry-wait|--min-free-gb|--torch-index)
      (($# >= 2)) || die "$1 needs a value" 2
      case $1 in
        --phases) PHASES=$2 ;;
        --gpu-policy) GPU_POLICY=$2 ;;
        --gpu-wait) GPU_WAIT=$2 ;;
        --retries) RETRIES=$2 ;;
        --retry-wait) RETRY_WAIT=$2 ;;
        --min-free-gb) MIN_FREE_GB=$2 ;;
        --torch-index) TORCH_INDEX=$2 ;;
      esac
      shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --no-setup) SETUP=0; shift ;;
    --no-overlap) OVERLAP=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1 (see --help)" 2 ;;
  esac
done

[[ $PHASES =~ ^[12](,[12])?$ ]] || die "--phases must be 1, 2 or 1,2 (got $PHASES)" 2
RUN1=0; RUN2=0
[[ ,$PHASES, == *,1,* ]] && RUN1=1
[[ ,$PHASES, == *,2,* ]] && RUN2=1
case $GPU_POLICY in wait|exclusive|fail|ignore) ;; *) die "--gpu-policy: wait, exclusive, fail or ignore" 2 ;; esac
for v in GPU_WAIT RETRIES RETRY_WAIT MIN_FREE_GB; do
  opt=${v,,}
  [[ ${!v} =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--${opt//_/-} must be a number (got ${!v})" 2
done
[[ $RETRIES =~ ^[0-9]+$ ]] || die "--retries must be a whole number" 2

# One run per repo: a second copy would write the same caches and outputs.
LOCK_FILE="$REPO_DIR/.run.lock"
if command -v flock >/dev/null; then
  exec 9>>"$LOCK_FILE"
  flock -n 9 || die "another run is in progress in this repo ($(cat "$LOCK_FILE" 2>/dev/null))"
  echo "pid $$, started $(date '+%F %T')" > "$LOCK_FILE"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/run_$STAMP.log"
FETCH_LOG="logs/fetch_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

export VNCULT_GPU_POLICY="$GPU_POLICY" VNCULT_GPU_WAIT_MIN="$GPU_WAIT"
export VNCULT_MIN_FREE_DISK_GB="$MIN_FREE_GB" PYTHONUNBUFFERED=1

if ((SMOKE)); then
  P1_ARGS=(--concepts ao_dai --templates scene --seeds 0)
  DATA_ROOT=data/smoke
  P2_ARGS=(--data-root "$DATA_ROOT" --limit-per-concept 4)
else
  P1_ARGS=()
  DATA_ROOT=data
  P2_ARGS=()
fi

PY=""
HF_CACHE=""
FETCH_PID=""
START=$SECONDS

say() { printf '[run %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
section() { printf '\n[run %s] ========== %s ==========\n' "$(date +%H:%M:%S)" "$*"; }
fmt_secs() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 / 1048576 }'; }

# shellcheck disable=SC2329  # called by the EXIT trap
cleanup() {
  if [[ -n $FETCH_PID ]] && kill -0 "$FETCH_PID" 2>/dev/null; then
    say "stopping the background fetch (pid $FETCH_PID); rerunning resumes it"
    kill "$FETCH_PID" 2>/dev/null || true
    wait "$FETCH_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'say "interrupted"; exit 130' INT TERM

explain_disk() {
  say "$1 stopped: not enough disk space."
  # Diagnostics only: none of these may end the script (set -e with pipefail).
  df -h "$REPO_DIR" ${HF_CACHE:+"$HF_CACHE"} 2>/dev/null | awk '!seen[$0]++' | sed 's/^/    /' || true
  say "space used by this project:"
  du -sh outputs "$DATA_ROOT" ${HF_CACHE:+"$HF_CACHE"} .venv 2>/dev/null | sed 's/^/    /' || true
  say "free some space (or put the model cache on a bigger disk: export HF_HOME=/path/huggingface)," \
      "then run the same command again: it resumes where it stopped."
}

explain_gpu() {
  say "$1: the GPU stayed unavailable."
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null \
      | sed 's/^/    /' || true
  fi
  free -g 2>/dev/null | sed 's/^/    /' || true
  say "stop the processes above, or wait longer (--gpu-wait <minutes>); --gpu-policy ignore" \
      "skips the checks. Running the same command again resumes where it stopped."
}

# run_with_retries LABEL CMD...: run CMD. After a GPU failure (75) or an out-of-memory kill
# (137), wait and run it again, up to $RETRIES times. Returns CMD's last exit code.
run_with_retries() {
  local label=$1 attempt=0 code
  shift
  while :; do
    code=0
    "$@" || code=$?
    case $code in
      0) return 0 ;;
      "$EXIT_NO_DISK") explain_disk "$label"; return "$code" ;;
      "$EXIT_GPU_BUSY"|"$EXIT_KILLED")
        if [[ $code == "$EXIT_KILLED" ]]; then
          say "$label was killed (exit 137), most likely by the kernel's out-of-memory killer:" \
              "on the GB10, CPU and GPU share memory, so other processes' use counts against it."
          free -g 2>/dev/null | sed 's/^/    /' || true
        fi
        if ((attempt >= RETRIES)) || [[ $GPU_POLICY == fail ]]; then
          explain_gpu "$label"
          return "$code"
        fi
        attempt=$((attempt + 1))
        say "$label: rerun $attempt of $RETRIES in ${RETRY_WAIT}s (finished work is kept)"
        sleep "$RETRY_WAIT" ;;
      *) say "$label failed (exit $code): see the messages above."; return "$code" ;;
    esac
  done
}

describe_exit() {
  case $1 in
    0) echo "done" ;;
    "$EXIT_NO_DISK") echo "stopped: not enough disk space (exit 74)" ;;
    "$EXIT_GPU_BUSY") echo "stopped: GPU unavailable (exit 75)" ;;
    "$EXIT_KILLED") echo "killed, likely out of memory (exit 137)" ;;
    skipped) echo "not run" ;;
    *) echo "failed (exit $1)" ;;
  esac
}

# --- 1 setup --------------------------------------------------------------------------

setup() {
  section "1/5 setup"
  say "repo $REPO_DIR; $(uname -sm); log $LOG"
  [[ $(uname -m) == aarch64 ]] || say "note: $(uname -m), not a GB10 (aarch64); any CUDA 13 GPU works"
  if command -v nvidia-smi >/dev/null; then
    local gpu driver
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)
    say "GPU: ${gpu:-unknown}, driver ${driver:-unknown}"
    if [[ $TORCH_INDEX == */cu13* && -n $driver && ${driver%%.*} -lt 580 ]]; then
      die "driver $driver is too old for CUDA 13 wheels (needs 580+): update it, or pass --torch-index https://download.pytorch.org/whl/cu128"
    fi
  else
    say "warning: nvidia-smi not found; the GPU checks below will tell whether CUDA works"
  fi

  if ((!SETUP)); then
    PY=$(command -v python3 || command -v python) || die "no python3 on PATH"
    say "--no-setup: using $PY as it is"
    return
  fi

  command -v python3 >/dev/null || die "python3 not found: sudo apt install python3 python3-venv"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python 3.10 or newer is needed (found $(python3 -V 2>&1))"
  if [[ ! -x .venv/bin/python ]]; then
    local free
    free=$(free_gb "$REPO_DIR")
    ((${free:-0} >= SETUP_FREE_GB)) \
      || die "the install needs about $SETUP_FREE_GB GB free in $REPO_DIR; there are $free GB" "$EXIT_NO_DISK"
    say "creating .venv"
    python3 -m venv .venv \
      || die "could not create .venv. On Ubuntu, install the venv module: sudo apt install python3-venv"
  fi
  PY="$REPO_DIR/.venv/bin/python"

  if ! "$PY" -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)' 2>/dev/null; then
    say "installing PyTorch for CUDA from $TORCH_INDEX (about 3-5 GB)"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
  fi
  # Pin the CUDA build, so the project's dependencies can't swap it for a generic wheel.
  "$PY" -m pip freeze | grep -iE '^(torch|torchvision)==' > .venv/torch-pins.txt
  local stamp=.venv/.vncult-installed want
  want=$(sha256sum pyproject.toml | cut -d' ' -f1)
  if [[ ! -f $stamp || $(cat "$stamp") != "$want" ]] || ! "$PY" -c 'import vncult' 2>/dev/null; then
    say "installing the project (keeping $(tr '\n' ' ' < .venv/torch-pins.txt))"
    "$PY" -m pip install --constraint .venv/torch-pins.txt -e ".[dev]"
    echo "$want" > "$stamp"
  else
    say "project already installed for this pyproject.toml"
  fi
}

# --- 2 checks, 3 models ---------------------------------------------------------------

checks() {
  section "2/5 checks"
  "$PY" -c 'import torch; ok = torch.cuda.is_available(); print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, GPU available: {ok}")'
  "$PY" -m vncult.envcheck --skip-pip-check --out reports/env/env_report.json \
    || die "the GPU environment check failed: fix the FAIL lines above, then run again"
  HF_CACHE=$("$PY" -c 'from huggingface_hub import constants; print(constants.HF_HUB_CACHE)')
  local args=(--phases "$PHASES") code=0
  ((SMOKE)) && args+=(--smoke)
  "$PY" -m vncult.preflight check "${args[@]}" || code=$?
  case $code in
    0) ;;
    "$EXIT_NO_DISK") explain_disk "the preflight check"; exit "$code" ;;
    "$EXIT_GPU_BUSY") explain_gpu "the preflight check"; exit "$code" ;;
    *) die "fix the FAIL lines above, then run again" "$code" ;;
  esac
}

models() {
  section "3/5 models"
  local code=0
  run_with_retries "model download" "$PY" -m vncult.preflight prefetch --phases "$PHASES" || code=$?
  ((code == 0)) || die "a model download failed (exit $code). If it stalled, rerun with HF_HUB_DISABLE_XET=1." "$code"
}

# --- 4 Phase 1, 5 Phase 2 -------------------------------------------------------------

phase1() {
  run_with_retries "Phase 1 render" "$PY" -m vncult.infer.generate ${P1_ARGS[@]+"${P1_ARGS[@]}"} \
    || return $?
  ((SMOKE)) || run_with_retries "Phase 1 gallery" "$PY" -m vncult.eval.gallery
}

start_fetch() {
  say "Phase 2's fetch runs in the background while Phase 1 renders. Watch it: tail -f $FETCH_LOG"
  "$PY" -m vncult.data.pipeline --only fetch ${P2_ARGS[@]+"${P2_ARGS[@]}"} > "$FETCH_LOG" 2>&1 &
  FETCH_PID=$!
}

finish_fetch() {  # wait for the background fetch; returns its exit code
  local code=0
  if kill -0 "$FETCH_PID" 2>/dev/null; then
    say "waiting for the background fetch to finish (tail -f $FETCH_LOG)"
  fi
  wait "$FETCH_PID" || code=$?
  FETCH_PID=""
  say "background fetch: $(describe_exit "$code"). Its last lines:"
  tail -n 10 "$FETCH_LOG" 2>/dev/null | sed 's/^/    /' || true
  return "$code"
}

phase2() {
  local from=fetch code=0
  if [[ -n $FETCH_PID ]]; then
    finish_fetch || code=$?
    case $code in
      0) from=dedupe ;;
      "$EXIT_NO_DISK") explain_disk "Phase 2 fetch"; return "$code" ;;
      *) say "the background fetch failed; running it again in the foreground" ;;
    esac
  fi
  run_with_retries "Phase 2" "$PY" -m vncult.data.pipeline --resume --from "$from" \
    ${P2_ARGS[@]+"${P2_ARGS[@]}"}
}

smoke_timings() {
  # Measured speeds from the smoke test, scaled to a full run.
  "$PY" - "$DATA_ROOT" <<'EOF' || true
import json, sys
from pathlib import Path

render = Path("outputs/base/ao_dai/scene__seed0.json")
if render.exists():
    rt = json.loads(render.read_text())["runtime"]
    per_image = rt["median_step_s"] * 30 + 2  # 30 steps plus text encoding and VAE decode
    print(f"    Phase 1: {rt['seconds']:.1f} s for the first render (includes warm-up), "
          f"{rt['median_step_s']:.2f} s/step -> 136 renders in about {136 * per_image / 60:.0f} min")
report = Path(sys.argv[1]) / "processed/steps/4_caption/report.json"
if report.exists():
    t = json.loads(report.read_text())["timing"]
    s = t.get("seconds_per_image_median")
    if s:
        print(f"    Phase 2 captions: {s:.1f} s/image -> about 1,000 images in {1000 * s / 3600:.1f} h")
fetch = Path(sys.argv[1]) / "processed/steps/1_fetch/report.json"
if fetch.exists():
    d = json.loads(fetch.read_text())["download"]
    s = d.get("seconds_per_request")
    if s:
        print(f"    Phase 2 downloads: {s:.2f} s/file -> about 1,400 files in {1400 * s / 60:.0f} min")
EOF
}

# --- main -------------------------------------------------------------------------------

setup
checks
models

P1_CODE=skipped; P1_TIME=0
P2_CODE=skipped; P2_TIME=0
if ((RUN1 && RUN2 && OVERLAP)); then
  start_fetch
fi

if ((RUN1)); then
  section "4/5 Phase 1: failure gallery"
  t0=$SECONDS; P1_CODE=0
  phase1 || P1_CODE=$?
  P1_TIME=$((SECONDS - t0))
fi

if ((RUN2)); then
  section "5/5 Phase 2: dataset pipeline"
  t0=$SECONDS
  if [[ $P1_CODE == "$EXIT_NO_DISK" ]]; then
    say "skipping Phase 2: the disk is full"
  elif [[ $P1_CODE == "$EXIT_GPU_BUSY" || $P1_CODE == "$EXIT_KILLED" ]]; then
    # Let the background fetch finish (it needs no GPU); the GPU steps would fail too.
    P2_CODE=0
    if [[ -n $FETCH_PID ]]; then finish_fetch || P2_CODE=$?; fi
    ((P2_CODE != 0)) || P2_CODE=$P1_CODE
    say "skipping Phase 2's GPU steps: the GPU is unavailable"
  else
    P2_CODE=0
    phase2 || P2_CODE=$?
  fi
  P2_TIME=$((SECONDS - t0))
fi

section "summary"
((RUN1)) && printf '    Phase 1  %-45s %s\n' "$(describe_exit "$P1_CODE")" "$(fmt_secs "$P1_TIME")"
((RUN2)) && printf '    Phase 2  %-45s %s\n' "$(describe_exit "$P2_CODE")" "$(fmt_secs "$P2_TIME")"
printf '    total    %-45s %s\n' "" "$(fmt_secs $((SECONDS - START)))"
((SMOKE)) && smoke_timings
say "outputs:"
du -sh outputs/base reports/figures "$DATA_ROOT/raw/images" "$DATA_ROOT/processed" \
  "$DATA_ROOT/cache" 2>/dev/null | sed 's/^/    /' || true
[[ -n $HF_CACHE ]] && du -sh "$HF_CACHE" 2>/dev/null | sed 's/^/    models: /' || true
if ((RUN2)) && [[ $P2_CODE == 0 ]]; then
  if ((SMOKE)); then
    say "dataset: $DATA_ROOT/processed/dataset/{train,test}.jsonl"
  else
    say "dataset: data/processed/dataset/{train,test}.jsonl. Next, the manual pass: README," \
        "Phase 2, \"The manual pass\"."
  fi
fi
say "log: $LOG"

for code in "$P1_CODE" "$P2_CODE"; do
  [[ $code == skipped || $code == 0 ]] || exit "$code"
done
exit 0

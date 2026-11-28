#!/usr/bin/env bash
# =============================================================================
# install_sageattention.sh
# Builds and installs SageAttention 2.2 into the Python environment that runs
# ComfyUI. Adapts to the machine it runs on (RunPod, Vast.ai, bare metal):
#
#   - finds ComfyUI's Python from the running process (venv, /venv/main, ...)
#   - reads torch's CUDA build (cu128, cu130, ...) and the GPUs present
#   - picks an installed CUDA toolkit that matches torch, or installs the
#     matching one with apt (Ubuntu) if none is found
#   - installs missing system pieces (git, Python headers) when possible
#   - builds against the environment's own torch and never modifies torch
#
# Tested targets: RTX 4090 (sm_89), RTX 5090 / RTX PRO 4000 / 4500 / 6000
# Blackwell (sm_120).
#
# Usage:
#   bash install_sageattention.sh
#
# Optional environment variables:
#   PY=/path/to/python      Use this Python instead of auto-detecting.
#   ARCHS=fleet|auto|"8.9;12.0"
#                           fleet (default) = 8.9;12.0, covers 4090 and all
#                           Blackwell cards so a moved volume keeps working;
#                           auto = only the GPU(s) in this machine.
#   AUTO_TOOLKIT=1          Install a matching CUDA toolkit with apt if none is
#                           found (default 1). Set 0 to only report.
#   SAGE_REF=v2.2.0         Git tag/branch/commit to build.
#   BUILD_DIR=...           Default: /workspace/build/SageAttention
#                           (or ~/build/SageAttention if /workspace is missing).
#   FORCE=1                 Rebuild even if a working 2.2 is installed.
#   MAX_JOBS_OVERRIDE=N     Force N parallel compile jobs (1 = safest, slowest).
# =============================================================================
set -Eeuo pipefail

SAGE_REPO="${SAGE_REPO:-https://github.com/thu-ml/SageAttention.git}"
SAGE_REF="${SAGE_REF:-v2.2.0}"
ARCHS="${ARCHS:-fleet}"
AUTO_TOOLKIT="${AUTO_TOOLKIT:-1}"
FORCE="${FORCE:-0}"
PY="${PY:-}"

if [[ -d /workspace && -w /workspace ]]; then BASE_DIR=/workspace; else BASE_DIR="$HOME"; fi
BUILD_DIR="${BUILD_DIR:-$BASE_DIR/build/SageAttention}"
LOG_DIR="${LOG_DIR:-$BASE_DIR/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/sageattention_install_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

STEP=0
TOTAL=9
CURRENT="start"
START_TS=$(date +%s)

step() { STEP=$((STEP + 1)); CURRENT="$*"; echo; echo "==== [$STEP/$TOTAL] $* ($(date +%H:%M:%S), +$(( $(date +%s) - START_TS ))s) ===="; }
info() { echo "  [info] $*"; }
ok()   { echo "  [ ok ] $*"; }
warn() { echo "  [WARN] $*"; }
die()  { echo "  [FAIL] $*"; echo "  Full log: $LOG_FILE"; exit 1; }
trap 'echo; echo "[FAIL] Step $STEP/$TOTAL ($CURRENT) failed at line $LINENO."; echo "Full log: $LOG_FILE"' ERR

SUDO=""
if [[ $EUID -ne 0 ]]; then
  command -v sudo >/dev/null 2>&1 && SUDO="sudo"
fi
APT_UPDATED=0
apt_install() {
  command -v apt-get >/dev/null 2>&1 || return 1
  if [[ $EUID -ne 0 && -z "$SUDO" ]]; then return 1; fi
  if [[ "$APT_UPDATED" == "0" ]]; then
    info "apt-get update"
    $SUDO apt-get update -q
    APT_UPDATED=1
  fi
  info "apt-get install $*"
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -q --no-install-recommends "$@"
}
download() { # url dest
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then wget -q "$1" -O "$2"
  else return 1; fi
}
ver_ge() { [[ "$(printf '%s\n' "$2" "$1" | sort -V | head -1)" == "$2" ]]; }  # ver_ge A B: A >= B
add_nvidia_repo() {
  dpkg -s cuda-keyring >/dev/null 2>&1 && return 0
  [[ -r /etc/os-release ]] || return 1
  # shellcheck disable=SC1091
  . /etc/os-release
  [[ "${ID:-}" == "ubuntu" ]] || { warn "NVIDIA apt repo is only set up automatically on Ubuntu (found ${ID:-unknown})"; return 1; }
  local nv_arch
  case "$(uname -m)" in x86_64) nv_arch=x86_64;; aarch64) nv_arch=sbsa;; *) return 1;; esac
  local repo="ubuntu${VERSION_ID//./}"
  info "Adding NVIDIA CUDA apt repository ($repo/$nv_arch)"
  command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 || apt_install curl
  local tmp; tmp=$(mktemp --suffix=.deb)
  download "https://developer.download.nvidia.com/compute/cuda/repos/$repo/$nv_arch/cuda-keyring_1.1-1_all.deb" "$tmp" || return 1
  $SUDO dpkg -i "$tmp"; rm -f "$tmp"
  APT_UPDATED=0
}

echo "SageAttention 2.2 installer"
echo "Log: $LOG_FILE"

# -----------------------------------------------------------------------------
step "Locate the Python that runs ComfyUI"
# -----------------------------------------------------------------------------
detect_py() {
  local pid venv cmd0 ppath exe c
  for pid in $(pgrep -f "main.py" || true); do
    [[ -r "/proc/$pid/environ" ]] || continue
    venv=$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^VIRTUAL_ENV=//p' | head -1)
    if [[ -n "$venv" && -x "$venv/bin/python" ]]; then
      echo "$venv/bin/python|running ComfyUI (PID $pid), venv $venv"; return
    fi
    cmd0=$(tr '\0' '\n' < "/proc/$pid/cmdline" | head -1)
    if [[ "$cmd0" == /* && -x "$cmd0" ]]; then
      echo "$cmd0|running ComfyUI (PID $pid), interpreter path"; return
    fi
    if [[ -n "$cmd0" ]]; then
      ppath=$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^PATH=//p' | head -1)
      exe=$(PATH="$ppath" command -v "$cmd0" 2>/dev/null || true)
      if [[ -n "$exe" ]]; then echo "$exe|running ComfyUI (PID $pid), resolved via its PATH"; return; fi
    fi
  done
  for c in "${VIRTUAL_ENV:-/nonexistent}/bin/python" /venv/main/bin/python \
           /workspace/*/ComfyUI/.venv*/bin/python /workspace/ComfyUI/.venv*/bin/python \
           /workspace/ComfyUI/venv/bin/python /workspace/ComfyUI/.venv/bin/python \
           /opt/ComfyUI/venv/bin/python "$HOME/ComfyUI/venv/bin/python"; do
    if [[ -x "$c" ]]; then echo "$c|common location (ComfyUI not running)"; return; fi
  done
}
if [[ -z "$PY" ]]; then
  FOUND=$(detect_py || true)
  PY="${FOUND%%|*}"
  [[ -n "$PY" ]] && info "Found via ${FOUND#*|}"
fi
[[ -n "$PY" && -x "$PY" ]] || die "Could not find ComfyUI's Python. Start ComfyUI first, or rerun with PY=/path/to/python"
ok "Python: $PY"

if "$PY" -m pip --version >/dev/null 2>&1; then
  PIP=("$PY" -m pip)
elif command -v uv >/dev/null 2>&1; then
  PIP=(uv pip --python "$PY")
else
  die "Neither pip nor uv is available for $PY"
fi
info "Package tool: ${PIP[*]}"

# -----------------------------------------------------------------------------
step "Inspect torch, CUDA build and GPUs"
# -----------------------------------------------------------------------------
ENV_OUT=$("$PY" - <<'EOF'
import os, sys, sysconfig
try:
    import torch
except Exception as e:
    print(f'TORCH_ERR="{type(e).__name__}"'); sys.exit(0)
print(f'PYVER={sys.version_info.major}.{sys.version_info.minor}')
print(f'PY_BASE="{sys.base_prefix}"')
print(f'TORCH_VER={torch.__version__}')
print(f'TORCH_CUDA={torch.version.cuda or "none"}')
caps, names = [], []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        c = torch.cuda.get_device_capability(i)
        caps.append(f"{c[0]}.{c[1]}")
        names.append(torch.cuda.get_device_name(i).replace(" ", "_"))
print(f'GPU_CAPS="{" ".join(sorted(set(caps)))}"')
print(f'GPU_NAMES="{" ".join(names)}"')
inc = sysconfig.get_paths()["include"]
print(f'PY_HEADERS={int(os.path.exists(os.path.join(inc, "Python.h")))}')
EOF
)
eval "$ENV_OUT"
[[ -z "${TORCH_ERR:-}" ]] || die "torch cannot be imported with $PY ($TORCH_ERR)"
info "Python $PYVER | torch $TORCH_VER | torch CUDA build $TORCH_CUDA"
[[ "$TORCH_CUDA" != "none" ]] || die "This torch build has no CUDA support"
[[ -n "$GPU_CAPS" ]] || die "No CUDA GPU visible to torch"

for name in $GPU_NAMES; do
  pretty=${name//_/ }
  case "$pretty" in
    *"RTX 4090"*) info "GPU: $pretty -> sm_89 (tested target)";;
    *"RTX 5090"*|*"RTX PRO 4000"*|*"RTX PRO 4500"*|*"RTX PRO 6000"*)
                  info "GPU: $pretty -> sm_120 Blackwell (tested target)";;
    *)            warn "GPU: $pretty is not a tested target; continuing by compute capability";;
  esac
done
for cap in $GPU_CAPS; do
  case "$cap" in
    8.0|8.6|8.9|9.0|12.0) ok "Compute capability $cap is supported by SageAttention 2.2";;
    *) die "Compute capability $cap is not supported by SageAttention 2.2";;
  esac
done

case "$ARCHS" in
  auto)  ARCH_LIST=$(echo "$GPU_CAPS" | tr ' ' ';');;
  fleet) ARCH_LIST="8.9;12.0";;
  *)     ARCH_LIST="$ARCHS";;
esac
for cap in $GPU_CAPS; do
  [[ ";$ARCH_LIST;" == *";$cap;"* ]] || ARCH_LIST="$ARCH_LIST;$cap"
done
info "Target GPU archs: $ARCH_LIST"

# -----------------------------------------------------------------------------
step "System prerequisites (git, Python headers)"
# -----------------------------------------------------------------------------
if command -v git >/dev/null 2>&1; then
  ok "git found"
else
  apt_install git ca-certificates || die "git is missing and could not be installed"
  ok "git installed"
fi

if [[ "$PY_HEADERS" == "1" ]]; then
  ok "Python.h found"
else
  warn "Python.h missing for Python $PYVER (base: $PY_BASE)"
  if [[ "$PY_BASE" == "/usr" ]]; then
    apt_install "python${PYVER}-dev" || die "Could not install python${PYVER}-dev"
    ok "python${PYVER}-dev installed"
  else
    die "This Python is not the system one ($PY_BASE); install its development headers manually"
  fi
fi

# -----------------------------------------------------------------------------
step "Find or install a CUDA toolkit matching torch CUDA $TORCH_CUDA"
# -----------------------------------------------------------------------------
NEED_MIN="0"
[[ ";$ARCH_LIST;" == *";12.0;"* ]] && NEED_MIN="12.8"
TORCH_MAJOR="${TORCH_CUDA%%.*}"

nvcc_version() { "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p'; }

declare -A SEEN=()
BEST=""; BEST_VER=""; BEST_RANK=0
for cand in "$(command -v nvcc 2>/dev/null || true)" /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
  [[ -n "$cand" && -x "$cand" ]] || continue
  real=$(readlink -f "$cand"); [[ -n "${SEEN[$real]:-}" ]] && continue; SEEN[$real]=1
  v=$(nvcc_version "$cand"); [[ -n "$v" ]] || continue
  if [[ "${v%%.*}" != "$TORCH_MAJOR" ]]; then
    info "nvcc $v at $cand: major differs from torch CUDA $TORCH_CUDA, skipped"; continue
  fi
  if ! ver_ge "$v" "$NEED_MIN"; then
    info "nvcc $v at $cand: too old for Blackwell (needs $NEED_MIN), skipped"; continue
  fi
  rank=1; [[ "$v" == "$TORCH_CUDA" ]] && rank=2
  info "nvcc $v at $cand: usable$([[ $rank == 2 ]] && echo ' (exact match)')"
  if (( rank > BEST_RANK )); then BEST="$cand"; BEST_VER="$v"; BEST_RANK=$rank; fi
done

if [[ -z "$BEST" ]]; then
  if [[ "$AUTO_TOOLKIT" != "1" ]]; then
    die "No CUDA toolkit matching torch CUDA $TORCH_CUDA found (AUTO_TOOLKIT=0)"
  fi
  warn "No matching CUDA toolkit found; installing cuda-toolkit $TORCH_CUDA with apt (driver is not touched)"
  add_nvidia_repo || die "Could not add the NVIDIA CUDA apt repository"
  info "Installing cuda-toolkit-${TORCH_CUDA/./-} (several GB, this can take a while)"
  apt_install "cuda-toolkit-${TORCH_CUDA/./-}" || die "apt could not install cuda-toolkit-${TORCH_CUDA/./-}"
  BEST="/usr/local/cuda-$TORCH_CUDA/bin/nvcc"
  [[ -x "$BEST" ]] || die "Toolkit installed but $BEST not found"
  BEST_VER=$(nvcc_version "$BEST")
fi

export CUDA_HOME
CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$BEST")")")"
export PATH="$CUDA_HOME/bin:$PATH"
ok "Using nvcc $BEST_VER (CUDA_HOME=$CUDA_HOME) for torch CUDA $TORCH_CUDA"
[[ "$BEST_VER" == "$TORCH_CUDA" ]] || info "Minor versions differ ($BEST_VER vs $TORCH_CUDA); this is normally fine"

# torch's CUDA headers include cuSPARSE/cuBLAS/cuSOLVER/cuRAND headers. Minimal
# toolkits (nvcc only) lack them, so check and fill the gaps.
REQ_HEADERS=(cuda_runtime.h cusparse.h cublas_v2.h cusolverDn.h curand.h)
TK_INCLUDES=("$CUDA_HOME/include" "$CUDA_HOME/targets/x86_64-linux/include" "$CUDA_HOME/targets/sbsa-linux/include")
missing_headers() {
  local h d found out=() cpath="${CPATH:-}"
  for h in "${REQ_HEADERS[@]}"; do
    found=0
    for d in "${TK_INCLUDES[@]}" ${cpath//:/ }; do [[ -f "$d/$h" ]] && { found=1; break; }; done
    (( found )) || out+=("$h")
  done
  echo "${out[*]}"
}
MISSING=$(missing_headers)
if [[ -z "$MISSING" ]]; then
  ok "CUDA library headers present in the toolkit"
else
  warn "Toolkit is missing headers: $MISSING"
  # 1) The NVIDIA pip packages installed with torch often ship these headers.
  SITE_DIRS=$("$PY" -c "import site, os, torch; d=set(site.getsitepackages()); d.add(os.path.dirname(os.path.dirname(torch.__file__))); print('\n'.join(sorted(d)))" 2>/dev/null || true)
  PIP_INC=""
  while read -r sd; do
    [[ -d "$sd/nvidia" ]] || continue
    while read -r inc; do PIP_INC="${PIP_INC:+$PIP_INC:}$inc"; done < <(find "$sd/nvidia" -maxdepth 3 -type d -name include 2>/dev/null)
  done <<< "$SITE_DIRS"
  if [[ -n "$PIP_INC" ]]; then
    export CPATH="${PIP_INC}${CPATH:+:$CPATH}"
    info "Added header dirs from torch's NVIDIA pip packages to CPATH"
  fi
  MISSING=$(missing_headers)
  # 2) Otherwise install the dev packages for this exact toolkit version with apt.
  if [[ -n "$MISSING" ]]; then
    warn "Still missing: $MISSING; installing CUDA $BEST_VER library dev packages with apt"
    TKV="${BEST_VER/./-}"
    add_nvidia_repo || die "Cannot add the NVIDIA apt repo; install libcusparse/libcublas/libcusolver/libcurand dev packages for CUDA $BEST_VER manually"
    apt_install "cuda-cudart-dev-$TKV" "libcusparse-dev-$TKV" "libcublas-dev-$TKV" "libcusolver-dev-$TKV" "libcurand-dev-$TKV" \
      || die "apt could not install the CUDA $BEST_VER dev packages"
    MISSING=$(missing_headers)
  fi
  [[ -z "$MISSING" ]] || die "Headers still missing after all attempts: $MISSING"
  ok "All required CUDA headers available"
fi

# -----------------------------------------------------------------------------
step "Check for an existing SageAttention install"
# -----------------------------------------------------------------------------
TORCH_BEFORE="$TORCH_VER"
SKIP_BUILD=0
EXISTING=$("$PY" -c "import importlib.metadata as m; print(m.version('sageattention'))" 2>/dev/null || true)
if [[ -z "$EXISTING" ]]; then
  info "SageAttention is not installed"
else
  info "Installed SageAttention: $EXISTING"
  if [[ "$EXISTING" == 1.* ]]; then
    warn "Version 1.x is known to give black images on Qwen/Wan; removing it"
    "${PIP[@]}" uninstall -y sageattention
  elif [[ "$EXISTING" == 2.2* && "$FORCE" != "1" ]]; then
    if "$PY" -c "import torch; from sageattention import sageattn_qk_int8_pv_fp16_cuda as f; q=torch.randn(1,8,256,128,device='cuda',dtype=torch.bfloat16); assert torch.isfinite(f(q,q,q,tensor_layout='HND')).all()" >/dev/null 2>&1; then
      ok "A working SageAttention $EXISTING is already installed; skipping the build (FORCE=1 to rebuild)"
      SKIP_BUILD=1
    else
      warn "Installed $EXISTING does not run on this GPU; rebuilding"
    fi
  fi
fi

# -----------------------------------------------------------------------------
step "Prepare build helpers and source"
# -----------------------------------------------------------------------------
if [[ "$SKIP_BUILD" == "1" ]]; then
  info "Skipped"
else
  info "Installing build helpers (ninja, packaging, wheel, setuptools) without touching torch"
  "${PIP[@]}" install --no-deps ninja packaging wheel setuptools

  mkdir -p "$(dirname "$BUILD_DIR")"
  if [[ -d "$BUILD_DIR/.git" ]]; then
    info "Updating existing source in $BUILD_DIR"
    git -C "$BUILD_DIR" reset --quiet --hard  # drop an earlier run's setup.py edit (below)
    git -C "$BUILD_DIR" fetch --tags --quiet origin
  else
    info "Cloning $SAGE_REPO into $BUILD_DIR"
    git clone --quiet "$SAGE_REPO" "$BUILD_DIR"
  fi
  if git -C "$BUILD_DIR" checkout --quiet "$SAGE_REF" 2>/dev/null; then
    ok "Checked out $SAGE_REF"
  else
    warn "Ref $SAGE_REF not found; using the default branch"
    DEF_BRANCH=$(git -C "$BUILD_DIR" symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#origin/##')
    git -C "$BUILD_DIR" checkout --quiet "${DEF_BRANCH:-main}"
    git -C "$BUILD_DIR" pull --quiet --ff-only || true
  fi
  info "Source commit: $(git -C "$BUILD_DIR" log -1 --format='%h %ad %s' --date=short)"
  SRC_VER=$(grep -oE "version *= *['\"][^'\"]+" "$BUILD_DIR/setup.py" | head -1 | sed -E "s/.*['\"]//" || true)
  info "Source version: ${SRC_VER:-unknown}"
  [[ "${SRC_VER:-2.2}" == 2.2* ]] || warn "Source version is not 2.2.x"

  if grep -q "TORCH_CUDA_ARCH_LIST" "$BUILD_DIR/setup.py"; then
    ok "setup.py honors TORCH_CUDA_ARCH_LIST; building for $ARCH_LIST"
  else
    warn "setup.py ignores TORCH_CUDA_ARCH_LIST; it builds only for the GPU(s) in this machine ($GPU_CAPS)."
    warn "If this environment later runs on a different GPU type, rerun this script there."
  fi

  # SageAttention 2.2.0's setup.py passes -std=c++17; newer torch headers stop with "#error C++20 or later".
  TORCH_INC=$("$PY" -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'include'))")
  if grep -qs "C++20 or later" "$TORCH_INC/torch/csrc/api/include/torch/all.h"; then
    sed -i 's/-std=c++17/-std=c++20/g' "$BUILD_DIR/setup.py"
    ok "torch $TORCH_VER needs C++20; setup.py switched from -std=c++17 to -std=c++20"
  fi
fi

# -----------------------------------------------------------------------------
step "Build and install SageAttention (several minutes)"
# -----------------------------------------------------------------------------
if [[ "$SKIP_BUILD" == "1" ]]; then
  info "Skipped"
else
  CPUS=$(nproc)
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r QUOTA PERIOD < /sys/fs/cgroup/cpu.max || true
    if [[ "${QUOTA:-max}" != "max" && -n "${PERIOD:-}" ]]; then CPUS=$(( QUOTA / PERIOD )); fi
  elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]]; then
    QUOTA=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); PERIOD=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    if (( QUOTA > 0 )); then CPUS=$(( QUOTA / PERIOD )); fi
  fi
  (( CPUS < 1 )) && CPUS=1
  # Free RAM = container limit minus what is already used (ComfyUI can hold 30+ GB).
  # /proc/meminfo shows the host inside containers, so prefer cgroup numbers.
  FREE_KB=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [[ -r /sys/fs/cgroup/memory.max && -r /sys/fs/cgroup/memory.current ]]; then
    LIM=$(cat /sys/fs/cgroup/memory.max); CUR=$(cat /sys/fs/cgroup/memory.current)
    if [[ "$LIM" != "max" ]]; then CG_FREE=$(( (LIM - CUR) / 1024 )); (( CG_FREE < FREE_KB )) && FREE_KB=$CG_FREE; fi
  elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes && -r /sys/fs/cgroup/memory/memory.usage_in_bytes ]]; then
    LIM=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes); CUR=$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes)
    CG_FREE=$(( (LIM - CUR) / 1024 )); (( CG_FREE > 0 && CG_FREE < FREE_KB )) && FREE_KB=$CG_FREE
  fi
  FREE_GB=$(( FREE_KB / 1024 / 1024 ))
  USABLE_GB=$(( FREE_GB - 4 ))               # keep 4 GB headroom for everything else
  MEM_JOBS=$(( USABLE_GB / 6 ))              # ~6 GB per nvcc job for these kernels
  JOBS=$CPUS; (( MEM_JOBS < JOBS )) && JOBS=$MEM_JOBS
  (( JOBS < 1 )) && JOBS=1; (( JOBS > 8 )) && JOBS=8
  [[ -n "${MAX_JOBS_OVERRIDE:-}" ]] && JOBS=$MAX_JOBS_OVERRIDE
  NEED_GB=$(( JOBS * 6 + 4 ))
  info "CPUs (container quota): $CPUS | free RAM now: ${FREE_GB} GB"
  info "RAM needed: ~6 GB per compile job + 4 GB headroom -> ${NEED_GB} GB for $JOBS job(s)"
  if (( FREE_GB < 10 )); then
    if pgrep -f "main.py" >/dev/null 2>&1; then
      die "Not enough RAM: ${FREE_GB} GB free, at least 10 GB needed. ComfyUI is running and holding memory; stop it (it is not needed for the build), then rerun with PY=$PY"
    fi
    die "Not enough RAM: ${FREE_GB} GB free, at least 10 GB needed (6 GB for one compile job + 4 GB headroom). Free memory or use a machine with more RAM."
  fi
  (( FREE_GB >= NEED_GB )) || die "Not enough RAM for $JOBS job(s): ${FREE_GB} GB free, ${NEED_GB} GB needed. Lower MAX_JOBS_OVERRIDE."
  ok "RAM check passed (${FREE_GB} GB free >= ${NEED_GB} GB needed)"
  # torch finds ninja on PATH; the ninja installed above lives in this Python's scripts directory, which
  # is not on PATH when the venv is not activated (then torch falls back to its slow serial backend).
  PATH="$("$PY" -c "import sysconfig; print(sysconfig.get_path('scripts'))"):$PATH"
  export PATH
  export MAX_JOBS=$JOBS
  export EXT_PARALLEL=1
  export NVCC_APPEND_FLAGS="--threads 1"
  export TORCH_CUDA_ARCH_LIST="$ARCH_LIST"
  info "Archs: $TORCH_CUDA_ARCH_LIST | progress lines look like [12/48]; compiler warnings are normal"
  info "The build runs at low priority and is the first process the OOM killer picks, so it cannot take ComfyUI down"

  (
    echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
    # pip (26.2+) refuses PIP_BUILD_CONSTRAINT together with --no-build-isolation, and some images export
    # it globally (RunPod's ComfyUI images). Build constraints only apply to isolated builds, so drop it
    # here; PIP_CONSTRAINT, which pins torch, stays.
    unset PIP_BUILD_CONSTRAINT
    cd "$BUILD_DIR"
    nice -n 15 "${PIP[@]}" install . --no-build-isolation --no-deps -v
  ) || die "Build failed. If you see 'Killed' or 'subcommand failed' with no compiler error, RAM ran out: rerun with MAX_JOBS_OVERRIDE=1"
  ok "Build finished"
fi

TORCH_AFTER=$("$PY" -c "import torch; print(torch.__version__)")
if [[ "$TORCH_AFTER" != "$TORCH_BEFORE" ]]; then
  warn "torch changed from $TORCH_BEFORE to $TORCH_AFTER. This should not happen; check the log."
else
  ok "torch unchanged ($TORCH_AFTER)"
fi

# -----------------------------------------------------------------------------
step "Verify kernels on every GPU"
# -----------------------------------------------------------------------------
"$PY" - <<'EOF'
import time, importlib.metadata as m
import torch, torch.nn.functional as F
import sageattention as sa
print(f"  sageattention {m.version('sageattention')} from {sa.__file__}")
kernels = ["sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton",
           "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda_sm90"]
print(f"  available kernels: {', '.join(k for k in kernels if hasattr(sa, k))}")
failed = False
for i in range(torch.cuda.device_count()):
    dev = f"cuda:{i}"
    name = torch.cuda.get_device_name(i); cap = torch.cuda.get_device_capability(i)
    q, k, v = (torch.randn(1, 24, 4096, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize(dev); t = time.time()
    for _ in range(10): F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize(dev); t_ref = (time.time() - t) / 10
    try:
        f = sa.sageattn_qk_int8_pv_fp16_cuda
        out = f(q, k, v, tensor_layout="HND")
        torch.cuda.synchronize(dev); t = time.time()
        for _ in range(10): f(q, k, v, tensor_layout="HND")
        torch.cuda.synchronize(dev); t_sage = (time.time() - t) / 10
        finite = torch.isfinite(out).all().item()
        cos = F.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item()
        good = finite and cos > 0.99
        failed |= not good
        print(f"  [{'ok' if good else 'FAIL'}] GPU{i} {name} sm_{cap[0]}{cap[1]}: int8_pv_fp16_cuda "
              f"finite={finite} cos={cos:.5f} | sdpa {t_ref*1e3:.2f} ms vs sage {t_sage*1e3:.2f} ms "
              f"({t_ref/t_sage:.2f}x)")
    except Exception as e:
        failed = True
        print(f"  [FAIL] GPU{i} {name}: {type(e).__name__}: {e}")
raise SystemExit(1 if failed else 0)
EOF
ok "All checks passed"

# -----------------------------------------------------------------------------
step "Done"
# -----------------------------------------------------------------------------
echo "  Python:   $PY"
echo "  torch:    $TORCH_AFTER (CUDA build $TORCH_CUDA)"
echo "  nvcc:     $BEST_VER ($CUDA_HOME)"
echo "  Archs:    $ARCH_LIST"
echo "  Time:     $(( $(date +%s) - START_TS ))s"
echo "  Log:      $LOG_FILE"
echo
echo "  Next: restart ComfyUI so it picks up the new package, then enable Sage per"
echo "  workflow with a patch node (mode sageattn_qk_int8_pv_fp16_cuda)."
echo "  Do NOT add --use-sage-attention to the ComfyUI launch command."

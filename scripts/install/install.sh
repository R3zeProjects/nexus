#!/usr/bin/env bash
# Friendly Linux installer for Nexus AI v0.7.4 (Ubuntu / Debian / Fedora / Arch).
#
# - Creates a clean isolated .venv automatically (safe for system Python)
# - Offers a simple preset choice: Standard, Light, or Full NVIDIA GPU
# - Auto-detects CPU ISA via /proc/cpuinfo (AVX-512 / AVX2 / AVX / SSE4.2),
#   verifies SHA-256 strictly, smoke-tests nexus-engine, and creates quick-start scripts.
#
# Usage:
#   ./install.sh
#   ./install.sh --preset standard --yes
#   ./install.sh --preset gpu
#   ./install.sh --isa avx2 --no-venv
set -euo pipefail

VERSION="v0.7.4"
ISA="auto"
PRESET=""
EXTRAS=""
PYTHON="${PYTHON:-python3}"
REPO="R3zeProjects/nexus"
NO_VENV=0
SKIP_ENGINE=0
INSTALL_TRITON=0
ASSUME_YES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)        VERSION="$2"; shift 2 ;;
    --isa)            ISA="$2"; shift 2 ;;
    --preset)         PRESET="$2"; shift 2 ;;
    --extras)         EXTRAS="$2"; shift 2 ;;
    --python)         PYTHON="$2"; shift 2 ;;
    --repo)           REPO="$2"; shift 2 ;;
    --no-venv)        NO_VENV=1; shift ;;
    --skip-engine)    SKIP_ENGINE=1; shift ;;
    --install-triton) INSTALL_TRITON=1; shift ;;
    -y|--yes)         ASSUME_YES=1; shift ;;
    -h|--help)
      cat <<'EOF'
Nexus AI v0.7.4 вЂ” Guided Linux Installer
Options:
  --preset MODE       standard (recommended) | light | gpu
  --version TAG       GitHub release tag to download engine from (default: v0.7.4)
  --isa TIER          CPU ISA tier: auto | avx512 | avx2 | avx | sse42 (default: auto)
  --extras LIST       Override pip extras (default depends on preset)
  --python BIN        Python interpreter (default: python3)
  --no-venv           Install into current Python environment instead of .venv
  --install-triton    Install triton for NF3/NF4 -> FP8 GPU acceleration
  --skip-engine       Skip downloading prebuilt nexus-engine binary
  -y, --yes           Non-interactive mode (uses standard preset if not specified)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (use --help)" >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT}/.venv"
BIN_DIR="${ROOT}/bin"
ENGINE_PATH="${BIN_DIR}/nexus-engine"

echo "============================================================"
echo "  Nexus AI ${VERSION} вЂ” Guided Linux Setup"
echo "  Local Memory В· Native LLM В· Image Gen В· Multimodal Studio"
echo "============================================================"

# --- Step 1: Check Python 3.10+ ---
echo ""
echo "[1/5] Checking Python 3.10+..."
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON} not found." >&2
  echo "Install Python 3.10+ first:" >&2
  echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y python3 python3-venv python3-pip" >&2
  echo "  Fedora:        sudo dnf install -y python3 python3-pip" >&2
  echo "  Arch:          sudo pacman -S python python-pip" >&2
  exit 1
fi

PY_VER="$("${PYTHON}" -c 'import sys; assert sys.version_info >= (3, 10), f"{sys.version_info.major}.{sys.version_info.minor}"; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "    Found Python ${PY_VER} ($(command -v "${PYTHON}"))"

HAS_NVIDIA=0
GPU_LABEL="CPU only"
if command -v nvidia-smi >/dev/null 2>&1; then
  SMI_OUT="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [[ -n "${SMI_OUT}" ]]; then
    HAS_NVIDIA=1
    GPU_LABEL="${SMI_OUT}"
  fi
fi
echo "    Detected GPU: ${GPU_LABEL}"

# --- Step 2: Select preset ---
echo ""
echo "[2/5] Selecting installation preset..."
if [[ -z "${PRESET}" ]]; then
  if [[ "${ASSUME_YES}" -eq 1 || ! -t 0 ]]; then
    PRESET="standard"
  else
    echo ""
    echo "  Choose how you want to install Nexus AI:"
    echo "    [1] Standard (Recommended) вЂ” Memory + Native LLM + Image & Studio UI"
    echo "    [2] Light (Fastest)        вЂ” Infinite Memory + Native LLM only"
    if [[ "${HAS_NVIDIA}" -eq 1 ]]; then
      echo "    [3] Full NVIDIA GPU        вЂ” Standard + PyTorch CUDA 12.4 + Diffusers + Triton"
    else
      echo "    [3] Full NVIDIA GPU        вЂ” (for machines with an NVIDIA GPU)"
    fi
    echo ""
    read -r -p "  Enter 1, 2, or 3 [default: 1]: " CHOICE || CHOICE="1"
    case "${CHOICE}" in
      2) PRESET="light" ;;
      3) PRESET="gpu" ;;
      *) PRESET="standard" ;;
    esac
  fi
fi

if [[ -z "${EXTRAS}" ]]; then
  case "${PRESET}" in
    light) EXTRAS="native" ;;
    gpu)   EXTRAS="native,image,studio" ;;
    *)     EXTRAS="native,image,studio" ;;
  esac
fi
if [[ "${PRESET}" == "gpu" ]]; then
  INSTALL_TRITON=1
fi
echo "    Selected preset: ${PRESET} (extras: ${EXTRAS})"

# --- Step 3: Prepare .venv & install ---
echo ""
echo "[3/5] Installing Nexus AI packages..."
TARGET_PY="${PYTHON}"
if [[ "${NO_VENV}" -eq 0 ]]; then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "    Creating clean virtual environment in .venv..."
    if ! "${PYTHON}" -m venv "${VENV_DIR}"; then
      echo "ERROR: Could not create virtual environment (.venv)." >&2
      echo "On Ubuntu/Debian, install venv support first:" >&2
      echo "  sudo apt update && sudo apt install -y python3-venv python3-pip" >&2
      exit 1
    fi
  fi
  TARGET_PY="${VENV_DIR}/bin/python"
  echo "    Using virtual environment: ${TARGET_PY}"
fi

"${TARGET_PY}" -m pip install --upgrade pip -q
if [[ -z "${EXTRAS}" ]]; then
  "${TARGET_PY}" -m pip install -e "${ROOT}"
else
  "${TARGET_PY}" -m pip install -e "${ROOT}[${EXTRAS}]"
fi

if [[ "${PRESET}" == "gpu" ]]; then
  echo "    Installing PyTorch CUDA 12.4 + Diffusers + Transformers + Accelerate..."
  "${TARGET_PY}" -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  "${TARGET_PY}" -m pip install diffusers transformers accelerate
fi

if [[ "${INSTALL_TRITON}" -eq 1 ]]; then
  echo "    Installing triton for NF3/NF4 -> FP8 GPU acceleration..."
  "${TARGET_PY}" -m pip install "triton>=3.0.0" || echo "Warning: triton install failed (optional)."
fi

# --- Step 4: Download SHA-256 verified Linux engine ---
echo ""
echo "[4/5] Probing /proc/cpuinfo & downloading verified Linux nexus-engine (${VERSION})..."
if [[ "${SKIP_ENGINE}" -eq 0 ]]; then
  mkdir -p "${BIN_DIR}"
  "${TARGET_PY}" -m nexus_simple.nexus_cli download-engine \
    --version "${VERSION}" \
    --isa "${ISA}" \
    --repo "${REPO}" \
    --dest "${ENGINE_PATH}"
  chmod +x "${ENGINE_PATH}"
else
  echo "    Skipped engine download (--skip-engine)."
fi

# --- Step 5: Create quick-start scripts & run doctor ---
echo ""
echo "[5/5] Creating quick-start scripts & verifying setup..."
cat > "${ROOT}/start-nexus-studio.sh" <<EOF
#!/usr/bin/env bash
cd "${ROOT}"
exec "${TARGET_PY}" -m nexus_simple.nexus_cli studio "\$@"
EOF
chmod +x "${ROOT}/start-nexus-studio.sh"

cat > "${ROOT}/nexus-doctor.sh" <<EOF
#!/usr/bin/env bash
cd "${ROOT}"
exec "${TARGET_PY}" -m nexus_simple.nexus_cli doctor "\$@"
EOF
chmod +x "${ROOT}/nexus-doctor.sh"

echo "    Created quick launchers:"
echo "      * ./start-nexus-studio.sh  (open Nexus Studio Web UI)"
echo "      * ./nexus-doctor.sh        (inspect CPU/GPU & engine status)"
echo ""

"${TARGET_PY}" -m nexus_simple.nexus_cli doctor

echo ""
echo "Ready! Quick commands:"
echo "  1. Open Web Studio :  ./start-nexus-studio.sh"
echo "  2. Check hardware  :  ./nexus-doctor.sh"
echo "  3. Draw an image   :  .venv/bin/nexus draw \"cyberpunk lighthouse\" -o out.png"
echo "  4. Run local GGUF  :  .venv/bin/nexus native --model model.gguf \"Hello!\""

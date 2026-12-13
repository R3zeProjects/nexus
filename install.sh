#!/usr/bin/env bash
# One-command Linux installer for Nexus AI v0.7.3 with automatic CPU ISA selection.
#
# Usage:
#   ./install.sh
#   ./install.sh --isa avx2
#   ./install.sh --extras all --install-triton
#   ./install.sh --skip-engine
set -euo pipefail

VERSION="v0.7.3"
ISA="auto"
EXTRAS="native,image,studio"
PYTHON="${PYTHON:-python3}"
REPO="R3zeProjects/nexus"
SKIP_ENGINE=0
INSTALL_TRITON=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)        VERSION="$2"; shift 2 ;;
    --isa)            ISA="$2"; shift 2 ;;
    --extras)         EXTRAS="$2"; shift 2 ;;
    --python)         PYTHON="$2"; shift 2 ;;
    --repo)           REPO="$2"; shift 2 ;;
    --skip-engine)    SKIP_ENGINE=1; shift ;;
    --install-triton) INSTALL_TRITON=1; shift ;;
    -h|--help)
      cat <<'EOF'
Nexus AI Linux Installer (v0.7.3)
Options:
  --version TAG       GitHub release tag to download engine from (default: v0.7.3)
  --isa TIER          CPU ISA tier: auto | avx512 | avx2 | avx | sse42 (default: auto)
  --extras LIST       Optional pip extras (default: native,image,studio; pass "" for core only)
  --python BIN        Python interpreter (default: python3)
  --install-triton    Install triton for NF3/NF4 -> FP8 GPU acceleration
  --skip-engine       Skip downloading prebuilt nexus-engine binary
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
BIN_DIR="${ROOT}/bin"
ENGINE_PATH="${BIN_DIR}/nexus-engine"

echo "==> Installing Nexus AI (${VERSION}, isa=${ISA}) from ${ROOT}"
if [[ -z "${EXTRAS}" ]]; then
  "${PYTHON}" -m pip install -e "${ROOT}"
else
  "${PYTHON}" -m pip install -e "${ROOT}[${EXTRAS}]"
fi

if [[ "${INSTALL_TRITON}" -eq 1 ]]; then
  echo "==> Installing triton for NF3/NF4 -> FP8 GPU acceleration..."
  "${PYTHON}" -m pip install "triton>=3.0.0"
fi

if [[ "${SKIP_ENGINE}" -eq 0 ]]; then
  mkdir -p "${BIN_DIR}"
  echo "==> Probing /proc/cpuinfo & downloading optimal Linux nexus-engine (${VERSION})..."
  "${PYTHON}" -m nexus_simple.nexus_cli download-engine \
    --version "${VERSION}" \
    --isa "${ISA}" \
    --repo "${REPO}" \
    --dest "${ENGINE_PATH}"
  chmod +x "${ENGINE_PATH}"
fi

echo ""
echo "==> Running nexus doctor..."
"${PYTHON}" -m nexus_simple.nexus_cli doctor

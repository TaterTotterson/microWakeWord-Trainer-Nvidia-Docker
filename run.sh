#!/usr/bin/env bash
set -euo pipefail

ROOTDIR="$(dirname "$(realpath "$0")")"

# Training convention
DATA_DIR="${DATA_DIR:-/data}"
HOST="${REC_HOST:-0.0.0.0}"
PORT="${REC_PORT:-8789}"

# Keep trainer UI deps separate from the training venv
VENV_DIR="${DATA_DIR}/.recorder-venv"
PY="${VENV_DIR}/bin/python"
PIP="${PY} -m pip"
PIN_FILE="${VENV_DIR}/.pinned_installed"

FASTAPI_VERSION="${REC_FASTAPI_VERSION:-0.115.6}"
UVICORN_VERSION="${REC_UVICORN_VERSION:-0.30.6}"
PY_MULTIPART_VERSION="${REC_PY_MULTIPART_VERSION:-0.0.9}"

echo "microWakeWord Trainer UI (Docker)"
echo "-> ROOTDIR:  ${ROOTDIR}"
echo "-> DATA_DIR: ${DATA_DIR}"
echo "-> URL:      http://localhost:${PORT}/"

mkdir -p "${DATA_DIR}"

install_ui_deps() {
  ${PIP} install \
    "fastapi==${FASTAPI_VERSION}" \
    "uvicorn[standard]==${UVICORN_VERSION}" \
    "python-multipart==${PY_MULTIPART_VERSION}" \
    "silero-vad>=5.0.0" \
    "numpy>=1.24.0" \
    "piper-phonemize-cross==1.2.1" \
    "faster-whisper>=1.0.0" \
    "av>=11,<19" \
    "onnx-asr[hub]>=0.12.0" \
    "nvidia-cublas-cu12" \
    "nvidia-cudnn-cu12==9.*"
}

# -----------------------------
# Trainer UI venv (separate)
# -----------------------------
if [[ ! -x "${PY}" ]]; then
  echo "Creating trainer UI venv: ${VENV_DIR}"
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

if [[ ! -f "${PIN_FILE}" ]]; then
  echo "Installing pinned trainer UI deps"
  ${PIP} install -U pip setuptools wheel
  install_ui_deps
  touch "${PIN_FILE}"
else
  echo "Reusing existing trainer UI venv (no upgrades)"
  if ! "${PY}" - "${FASTAPI_VERSION}" "${UVICORN_VERSION}" "${PY_MULTIPART_VERSION}" <<'PY' >/dev/null 2>&1
import importlib.metadata as md
import sys

fastapi_version, uvicorn_version, multipart_version = sys.argv[1:4]

def version_tuple(value):
    parts = []
    for token in str(value).replace("-", ".").split("."):
        if token.isdigit():
            parts.append(int(token))
        else:
            digits = "".join(ch for ch in token if ch.isdigit())
            if digits:
                parts.append(int(digits))
            break
    return tuple(parts)

exact = {
    "fastapi": fastapi_version,
    "uvicorn": uvicorn_version,
    "python-multipart": multipart_version,
    "piper-phonemize-cross": "1.2.1",
}
minimum = {
    "silero-vad": "5.0.0",
    "numpy": "1.24.0",
    "faster-whisper": "1.0.0",
    "onnx-asr": "0.12.0",
    "nvidia-cudnn-cu12": "9.0.0",
}
present = (
    "torch",
    "nvidia-cublas-cu12",
)

for package, expected in exact.items():
    if md.version(package) != expected:
        raise SystemExit(1)
for package, minimum_version in minimum.items():
    if version_tuple(md.version(package)) < version_tuple(minimum_version):
        raise SystemExit(1)
for package in present:
    md.version(package)
PY
  then
    echo "UI dependencies missing or stale; installing recorder dependencies"
    install_ui_deps
  fi
fi

# The CPU and GPU distributions install into the same Python package.
check_recorder_onnxruntime() {
  "${PY}" - <<'ORT_CHECK'
from importlib.metadata import PackageNotFoundError, version

try:
    version("onnxruntime")
except PackageNotFoundError:
    pass
else:
    raise RuntimeError("The CPU ONNX Runtime overlaps the GPU installation")

version("onnxruntime-gpu")

import onnxruntime as ort

# Silero speech QA calls this before creating its inference session.
ort.SessionOptions()
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise RuntimeError("ONNX Runtime is missing its CUDA provider")
ORT_CHECK
}

if ! check_recorder_onnxruntime >/dev/null 2>&1; then
  echo "Installing or repairing recorder ONNX Runtime"
  # Removing the GPU install record ensures pip restores the shared files
  # even when that wheel version is already registered in the persistent venv.
  "${PY}" -m pip uninstall -y onnxruntime onnxruntime-gpu
  "${PY}" -m pip install "onnxruntime-gpu[cuda,cudnn]<1.27"
  if ! check_recorder_onnxruntime; then
    echo "Recorder ONNX Runtime self-check failed after repair; see the error above." >&2
    exit 1
  fi
fi

# Faster Whisper/CTranslate2 loads these CUDA libraries before Python starts.
# They live in the persistent UI venv so both Docker image variants can use GPU STT.
WHISPER_CUDA_LIBRARY_PATH="$("${PY}" - <<'PY'
from importlib.util import find_spec
from pathlib import Path


def package_directory(name):
    try:
        spec = find_spec(name)
    except (ImportError, AttributeError, ValueError):
        return ""
    if spec is None:
        return ""

    for location in spec.submodule_search_locations or ():
        if location:
            return str(Path(location).resolve())

    origin = spec.origin
    if origin and origin not in {"built-in", "frozen"}:
        return str(Path(origin).resolve().parent)
    return ""


paths = [
    package_directory("nvidia.cublas.lib"),
    package_directory("nvidia.cudnn.lib"),
]
print(":".join(dict.fromkeys(path for path in paths if path)))
PY
)"
if [[ -n "${WHISPER_CUDA_LIBRARY_PATH}" ]]; then
  export LD_LIBRARY_PATH="${WHISPER_CUDA_LIBRARY_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# Faster Whisper still uses PyAV's metadata_errors argument, removed in
# PyAV 19. Exercise its real decoder without downloading or loading a model.
check_whisper_decoder() {
  "${PY}" - <<'PYAV_CHECK'
import io
import wave
from faster_whisper.audio import decode_audio

buffer = io.BytesIO()
with wave.open(buffer, "wb") as stream:
    stream.setnchannels(1)
    stream.setsampwidth(2)
    stream.setframerate(16000)
    stream.writeframes(b"\0\0" * 1600)
buffer.seek(0)
if decode_audio(buffer, sampling_rate=16000).size != 1600:
    raise RuntimeError("Whisper audio decoder returned incomplete audio")
PYAV_CHECK
}

if ! check_whisper_decoder >/dev/null 2>&1; then
  echo "Whisper audio decoder is incompatible; repairing PyAV (models and training data are kept)"
  "${PY}" -m pip install "av>=11,<19"
  if ! check_whisper_decoder; then
    echo "Whisper audio decoder self-check failed after repair; see the error above." >&2
    exit 1
  fi
fi

# -----------------------------
# Trainer server env
# -----------------------------
export DATA_DIR="${DATA_DIR}"
export STATIC_DIR="${ROOTDIR}/static"
export PERSONAL_DIR="${DATA_DIR}/personal_samples"
export CAPTURED_DIR="${DATA_DIR}/captured_audio"
export NEGATIVE_DIR="${DATA_DIR}/negative_samples"
export TRAINED_WAKE_WORDS_DIR="${DATA_DIR}/trained_wake_words"

# IMPORTANT: leave training venv creation to /api/train inside trainer_server.py
# but still set TRAIN_CMD so the server knows how to invoke training once ready
export TRAIN_CMD="source '${DATA_DIR}/.venv/bin/activate' && train_wake_word --data-dir='${DATA_DIR}'"

echo "Launching uvicorn on ${HOST}:${PORT}"
cd "${ROOTDIR}"
exec "${VENV_DIR}/bin/uvicorn" trainer_server:app --host "${HOST}" --port "${PORT}" --timeout-graceful-shutdown 2

#!/usr/bin/env bash
# One-time setup on Ubuntu or Debian, ideally with an NVIDIA GPU (for example a Lightning AI Studio).
# Usage: bash scripts/setup_linux.sh [--with-avatar]
set -euo pipefail
cd "$(dirname "$0")/.."

SUDO=$(command -v sudo || true)
$SUDO apt-get update -y
# PortAudio for sounddevice, espeak-ng for Kokoro's fallback phonemes, ffmpeg for avatar clips.
$SUDO apt-get install -y libportaudio2 espeak-ng ffmpeg

PY=${PYTHON:-python3.11}
if ! command -v "$PY" >/dev/null; then
  echo "Python 3.11 is required. On a Lightning Studio: conda create -y -n raddhe python=3.11" >&2
  echo "then: conda activate raddhe && PYTHON=python bash scripts/setup_linux.sh" >&2
  exit 1
fi
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt

command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do curl -sf http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
ollama pull qwen2.5:14b-instruct

# Fetch the speech models now: with --photo the demo runs with Hugging Face offline.
.venv/bin/python -c "from stt.transcriber import _whisper; _whisper()"
.venv/bin/python -c "
from tts.speaker import _kokoro_pipeline
for lang, voice in (('en', 'af_heart'), ('es', 'ef_dora')):
    list(_kokoro_pipeline(lang)('Hola.' if lang == 'es' else 'Hello.', voice=voice))
"

if [ "${1:-}" = "--with-avatar" ]; then
  .venv/bin/python -c "
from pathlib import Path
from huggingface_hub import snapshot_download
from ampixa_talkinghead.weights import HF_REPO, HF_REVISION
snapshot_download(HF_REPO, revision=HF_REVISION,
                  local_dir=Path.home() / '.cache' / 'ampixa_talkinghead' / 'weights')
"
fi

echo "Done. Start the demo: .venv/bin/python -m pipeline.web_demo --browser-mic"

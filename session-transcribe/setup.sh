#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon): whisper.cpp + ffmpeg via Homebrew, plus the models.
set -euo pipefail
brew install whisper-cpp ffmpeg
mkdir -p ~/whisper-models && cd ~/whisper-models
# Speech model: large-v3-turbo, 5-bit quantized (~550 MB). Accurate and fast on M-series GPUs.
[ -s ggml-large-v3-turbo-q5_0.bin ] || curl -L --fail -o ggml-large-v3-turbo-q5_0.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin
# Voice-activity model: skips the silence that makes up most of each player's track.
[ -s ggml-silero-v6.2.0.bin ] || curl -L --fail -o ggml-silero-v6.2.0.bin \
  https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin
cd - >/dev/null
[ -f config.json ] || cp config.example.json config.json
echo "Setup done. Next: edit config.json speakers, then: python3 session_transcribe.py <craig.zip> --list"

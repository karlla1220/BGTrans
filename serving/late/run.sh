#!/usr/bin/env bash
# Late-interaction 인코더: vultr/VultronRetrieverPrime-Qwen3.5-8B-v2를 sentence-transformers로 띄운다(:8113, /v1/queries).
# docs/SETUP.md 1절. 모델은 미리 받아 둔다(컨테이너는 오프라인으로 돈다):
#   hf download vultr/VultronRetrieverPrime-Qwen3.5-8B-v2 --revision 0c37c703616237baf81c2f1e34ec183ace098d68
#   VLLM_IMAGE  베이스 이미지, 기본 vllm/vllm-openai:v0.32.0-aarch64(ARM). x86_64는 vllm/vllm-openai:v0.32.0
#   PORT        기본 8113
set -euo pipefail
cd "$(dirname "$0")"
docker build -q --build-arg BASE="${VLLM_IMAGE:-vllm/vllm-openai:v0.32.0-aarch64}" -t bgtrans-late:latest .
docker rm -f vultron 2>/dev/null || true
docker run -d --name vultron -p "${PORT:-8113}:8000" --restart unless-stopped --gpus all --ipc=host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -e HF_HUB_OFFLINE=1 \
  -e MODEL=vultr/VultronRetrieverPrime-Qwen3.5-8B-v2 -e REV=0c37c703616237baf81c2f1e34ec183ace098d68 -e NAME=vultron \
  bgtrans-late:latest

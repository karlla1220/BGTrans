#!/usr/bin/env bash
# Dense 인코더: nvidia/Nemotron-3.5-Embed-8B-BF16을 vLLM으로 띄운다(:8107, /v2/embed). docs/SETUP.md 1절.
#   VLLM_IMAGE  기본 vllm/vllm-openai:v0.32.0-aarch64(ARM, DGX Spark). x86_64는 vllm/vllm-openai:v0.32.0
#   PORT        기본 8107
#   GPU_MEM     vLLM --gpu-memory-utilization, 기본 0.20(통합 메모리 121GiB 기준 약 24GiB). 전용 GPU면 그 메모리에 맞춘다
set -euo pipefail
IMG=${VLLM_IMAGE:-vllm/vllm-openai:v0.32.0-aarch64}
MODEL=nvidia/Nemotron-3.5-Embed-8B-BF16
REV=781e779ee4ca9c2d2a4f38321993556baeab49a1  # BGTrans DB를 만든 판. 바꾸면 TM 청크 벡터를 다시 만든다(build_tm_dense.py)
docker rm -f nemotron-embed 2>/dev/null || true
docker run -d --name nemotron-embed -p "${PORT:-8107}:8000" --restart unless-stopped --gpus all --ipc=host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v embed-cache-vllm:/root/.cache/vllm -v embed-cache-flashinfer:/root/.cache/flashinfer \
  "$IMG" "$MODEL" --revision "$REV" --served-model-name nemotron-embed "$MODEL" \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization "${GPU_MEM:-0.20}" \
  --compilation-config '{"compile_mm_encoder":true}' \
  --chat-template-content-format openai --host 0.0.0.0 --port 8000

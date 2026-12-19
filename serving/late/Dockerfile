ARG BASE=vllm/vllm-openai:v0.32.0-aarch64
FROM ${BASE}
RUN uv pip install --system "sentence-transformers[image]>=6.0.0" "transformers>=5.4.0"
COPY server.py /app/server.py
ENTRYPOINT ["python3", "/app/server.py"]

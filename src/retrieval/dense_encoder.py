"""Dense 서버(Nemotron-Embed, `/v2/embed`)로 문장 벡터를 만든다. TM 청크는 문서 쪽, 질의 문장은 쿼리 쪽."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import httpx
import numpy as np

DIM = 4096


def embed(
    client: httpx.Client, url: str, texts: Sequence[str], input_type: Literal["query", "document"]
) -> np.ndarray:
    """정규화한 float16 [len(texts), DIM]."""
    body = {
        "model": "nemotron-embed",
        "input_type": input_type,
        "inputs": [{"content": [{"type": "text", "text": t}]} for t in texts],
        "embedding_types": ["float"],
        "truncate": "END",
    }
    r = client.post(f"{url}/v2/embed", json=body, timeout=600)
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"]["float"], dtype=np.float32)
    if v.shape != (len(texts), DIM):
        raise ValueError(f"Dense 벡터 모양이 이상하다: {v.shape}")
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)

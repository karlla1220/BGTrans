"""Late-interaction 서버(Vultron, `/v1/queries`)로 텍스트의 토큰 벡터를 만든다.

모델카드상 텍스트 입력은 쿼리 경로만 문서화돼 있다(문서 쪽은 페이지 이미지용). 서버가 쿼리 뒤에
패딩 토큰 10개를 붙여 인코딩하며, 그 10개의 출력 벡터는 잘라 낸다(용어 토큰 벡터·질의 토큰 벡터 모두 같은 규칙).
"""

from __future__ import annotations

import base64
from collections.abc import Sequence

import httpx
import numpy as np

QUERY_PAD = 10
DIM = 4096


def encode_queries(
    client: httpx.Client, url: str, texts: Sequence[str], batch: int = 16
) -> list[np.ndarray]:
    """텍스트마다 float16 [토큰 수, DIM] 토큰 벡터(패딩 제외)."""
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch):
        r = client.post(
            f"{url}/v1/queries",
            json={"texts": list(texts[i : i + batch]), "encoding": "base64"},
            timeout=600,
        )
        r.raise_for_status()
        for d in r.json()["data"]:
            v = np.frombuffer(base64.b64decode(d["data"]), dtype="<f2").reshape(d["shape"])
            if v.shape[0] <= QUERY_PAD or v.shape[1] != DIM:
                raise ValueError(f"토큰 벡터 모양이 이상하다: {v.shape}")
            out.append(v[:-QUERY_PAD].copy())
    return out

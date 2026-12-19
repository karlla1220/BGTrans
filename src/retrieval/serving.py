"""상시 서빙 질의 벡터 공급자: 문장마다 두 서버를 불러 `QueryVectors`를 만든다.

- 토큰 벡터: Late-interaction 서버(Vultron, `/v1/queries`) → 용어 순위(E5z)
- 문장·절 벡터: Dense 서버(Nemotron-Embed, `/v2/embed`, 쿼리 쪽) → TM dense 경로, TM 절 몫, 관련 규칙.
  문장과 절(`query_clauses`)을 한 번에 보낸다

서버가 응답하지 않으면 `httpx` 오류로 멈춘다(다른 경로로 넘어가지 않는다).
"""

from __future__ import annotations

from collections.abc import Callable

import httpx

from src.retrieval.dense_encoder import embed
from src.retrieval.late_encoder import encode_queries
from src.retrieval.normalize import query_clauses
from src.retrieval.retrieve import QueryVectors


def serving_vectors(
    client: httpx.Client, late_url: str, dense_url: str
) -> Callable[[str], QueryVectors]:
    def source(text: str) -> QueryVectors:
        dense = embed(client, dense_url, [text, *query_clauses(text)], "query")
        return QueryVectors(
            tokens=encode_queries(client, late_url, [text])[0], dense=dense[0], clauses=dense[1:]
        )

    return source

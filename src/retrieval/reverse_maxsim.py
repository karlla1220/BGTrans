"""역방향 MaxSim(E5): 용어의 토큰마다 질의 토큰 중 가장 비슷한 것을 찾아 평균낸다.

용어 쪽 토큰 벡터는 `glossary_tokens` 테이블에 미리 계산해 두었고(Cross-encoder 계열 자리의 late-interaction
모델), 질의 쪽 토큰 벡터는 호출하는 쪽이 넘긴다(배치 사전계산 또는 서빙). 점수는 용어별 보정을 적용한다:
`(점수 - score_mu) / score_sd`. 평균·표준편차는 평가 문장을 뺀 TM 문장 1,500개에 대한 용어별 점수다.
흔한 낱말로만 된 용어가 아무 문장에서나 높은 점수를 받는 것을 누른다.

numpy만 쓴다(torch 없음). 질의 한 문장 × 용어 1,637개는 5천여 토큰 행과 질의 토큰의 행렬곱 한 번이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SD_FLOOR = 1e-3  # 3차 `refine_e5.py`의 `std().clamp(min=1e-3)`


@dataclass(frozen=True, slots=True)
class TermTokens:
    """용어 토큰 벡터와 보정값. 만든 뒤에는 바꾸지 않는다."""

    ids: tuple[str, ...]
    vectors: np.ndarray  # float32 [토큰 행 수, 차원], 용어 순서대로 이어 붙임
    starts: np.ndarray  # int64 [용어 수], 용어별 첫 행 위치
    lengths: np.ndarray  # int64 [용어 수]
    mu: np.ndarray  # float32 [용어 수]
    sd: np.ndarray  # float32 [용어 수]


def load_term_tokens(tokens_table) -> TermTokens:
    """`glossary_tokens` 테이블(id, tokens, score_mu, score_sd)을 읽는다."""
    arrow = tokens_table.search().limit(1_000_000).to_arrow()
    col = arrow.column("tokens").combine_chunks()
    flat = col.values.values.to_numpy(zero_copy_only=False)
    dim = col.values.type.list_size
    lengths = np.diff(col.offsets.to_numpy()).astype(np.int64)
    return term_tokens_from_arrays(
        ids=arrow.column("id").to_pylist(),
        flat=flat.reshape(-1, dim),
        lengths=lengths,
        mu=arrow.column("score_mu").to_numpy(zero_copy_only=False),
        sd=arrow.column("score_sd").to_numpy(zero_copy_only=False),
    )


def term_tokens_from_arrays(
    ids: list[str], flat: np.ndarray, lengths: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> TermTokens:
    if (lengths < 1).any():
        raise ValueError("토큰이 없는 용어가 있다")
    if int(lengths.sum()) != flat.shape[0] or len(ids) != len(lengths):
        raise ValueError("용어 토큰 행 수가 길이 합과 다르다")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    return TermTokens(
        ids=tuple(ids),
        vectors=np.ascontiguousarray(flat, dtype=np.float32),
        starts=starts,
        lengths=lengths.astype(np.int64),
        mu=np.asarray(mu, dtype=np.float32),
        sd=np.asarray(sd, dtype=np.float32),
    )


def raw_scores(query_tokens: np.ndarray, terms: TermTokens) -> np.ndarray:
    """용어마다 `mean_t max_q <용어 토큰 t, 질의 토큰 q>`. 반환 float32 [용어 수]."""
    q = np.asarray(query_tokens, dtype=np.float32)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != terms.vectors.shape[1]:
        raise ValueError(f"질의 토큰 벡터 모양이 이상하다: {q.shape}")
    if len(terms.lengths) == 0:  # 용어가 없는 언어(새 언어)
        return np.zeros(0, np.float32)
    best = (terms.vectors @ q.T).max(axis=1)
    return np.add.reduceat(best, terms.starts) / terms.lengths


def calibrated_scores(query_tokens: np.ndarray, terms: TermTokens) -> np.ndarray:
    """용어별 보정 점수(E5z)."""
    return (raw_scores(query_tokens, terms) - terms.mu) / np.maximum(terms.sd, SD_FLOOR)



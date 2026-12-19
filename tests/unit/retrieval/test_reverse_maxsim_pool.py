"""역방향 MaxSim(E5)과 후보 풀의 단위 테스트."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval.pool import candidate_pool
from src.retrieval.reverse_maxsim import (
    calibrated_scores,
    raw_scores,
    term_tokens_from_arrays,
)


def make_terms(mu=None, sd=None):
    # 용어 a: 토큰 e0, e1 / 용어 b: 토큰 e2 / 용어 c: 토큰 e0
    flat = np.eye(4, dtype=np.float16)[[0, 1, 2, 0]]
    lengths = np.array([2, 1, 1])
    return term_tokens_from_arrays(
        ["a", "b", "c"],
        flat,
        lengths,
        np.zeros(3) if mu is None else mu,
        np.ones(3) if sd is None else sd,
    )


def test_raw_scores_are_mean_of_max_over_query_tokens():
    terms = make_terms()
    q = np.eye(4, dtype=np.float32)[[0, 2]]  # 질의 토큰 e0, e2
    s = raw_scores(q, terms)
    # a: (max(e0·q)=1 + max(e1·q)=0)/2 = 0.5, b: 1, c: 1
    assert np.allclose(s, [0.5, 1.0, 1.0])


def test_calibration_uses_per_term_mu_sd_and_floors_sd():
    terms = make_terms(mu=np.array([0.5, 0.0, 0.9]), sd=np.array([0.25, 0.0, 0.1]))
    q = np.eye(4, dtype=np.float32)[[0, 2]]
    z = calibrated_scores(q, terms)
    assert np.allclose(z, [0.0, 1.0 / 1e-3, (1.0 - 0.9) / 0.1])


def test_bad_shapes_fail_loudly():
    terms = make_terms()
    with pytest.raises(ValueError):
        raw_scores(np.zeros((0, 4), dtype=np.float32), terms)
    with pytest.raises(ValueError):
        raw_scores(np.zeros((2, 5), dtype=np.float32), terms)
    with pytest.raises(ValueError):
        term_tokens_from_arrays(["a"], np.zeros((2, 4)), np.array([0, 2]), np.zeros(1), np.ones(1))


def test_pool_keeps_dictionary_hits_even_beyond_depth():
    ranked = ["r1", "r2", "r3", "r4"]
    assert candidate_pool(["h1", "h2"], ranked, 3) == ["h1", "h2", "r1"]
    assert candidate_pool(["h1", "h2", "h3"], ranked, 2) == [
        "h1",
        "h2",
        "h3",
    ]  # 적중은 자르지 않는다
    assert candidate_pool(["h1", "h2", "h3"], ranked, 2, keep_head=False) == ["h1", "h2"]
    assert candidate_pool(["h1"], ["h1", "r1"], 5) == ["h1", "r1"]  # 중복 제거

"""후보 풀: 사전 적중(E3 → E1)을 앞에 두고 점수 순위(E5z 또는 E4)로 클래스당 깊이까지 채운다.

재현율을 먼저 지킨다. 사전 적중은 깊이로 자르지 않는다(적중이 깊이보다 많으면 적중 전체가 풀이다).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def candidate_pool(
    dictionary_hits: Iterable[str], ranked: Sequence[str], depth: int, *, keep_head: bool = True
) -> list[str]:
    """사전 적중 → 점수 순위 순서로 `depth`개까지. `keep_head=False`는 3차 평가식(적중도 깊이에서 자름)."""
    head = list(dict.fromkeys(dictionary_hits))
    seen = set(head)
    fill = [d for d in ranked if d not in seen]
    pool = head + fill[: max(depth - len(head), 0)]
    return pool if keep_head else pool[:depth]

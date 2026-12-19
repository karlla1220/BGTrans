"""TM 조회: 후보를 넉넉히 모은 뒤, 요소(문형·고유명사) 몫 자리와 일반 자리를 상한을 따로 두고 고른다.

후보 경로(경로마다 상위 N개)
- terms: 질의 용어를 가진 TM(`tm.pn_ids/kw_ids/gt_ids` 배열 필터). 순위는 용어 공유 가중합(고유명사 1.0,
  키워드 0.5, 게임 용어 0.25) + BM25 동점 처리(S2 A3-2의 W+B)
- bm25: TM 전체 `source_lemma` 전문 검색
- dense: `tm_chunks` 청크 벡터 검색(문서마다 가장 비슷한 청크)
평가 쿼리 행(`is_eval_query`)과 `exclude_ids`는 모든 경로에서 뺀다.

고르기(`experiments/tm_clause/quota_split.py`)
- 몫(`quota_tm`): 원문 전체에서 걸린 요소(중복 없음)마다 자기 후보 목록 1위 TM을 직접 가져간다. 다른 자리가 고른 TM에
  그 요소가 있어도 건너뛰지 않는다. 두 요소의 1위가 같은 TM(또는 같은 원문 글자)이면 TM 하나를 함께 가져간다.
  몫 TM은 상한까지이고, 넘으면 DB에서 드문 요소(그 요소를 가진 TM 행 수가 적은 것)부터 준다. 못 받은 요소(상한 초과)와
  후보가 없는 요소는 보고한다(조용히 빠지지 않게)
- 일반 자리(`general_tm`): 순위 목록들(문장 단위 RRF 순, 절마다 Dense, 절마다 BM25)에서 탐욕 선택. 후보의 이득은
  목록마다 1/(RRF_K+순위) × 0.5^(그 목록에서 이미 고른 수)의 합이라, 한 절·한 목록만 채우지 않고 여러 절로 퍼진다
- 이름 행(`source_key`가 이름 칸)은 전체에서 1개까지, 같은 원문 글자는 한 번만 넣는다
TM이 많으면 번역이 예문에 끌려가므로 상한을 둔다.

순수 함수만 둔다. 테이블은 인자로 받는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

TERM_WEIGHTS: Mapping[str, float] = {"proper_noun": 1.0, "keyword": 0.5, "game_term": 0.25}
ID_COLUMNS: Mapping[str, str] = {
    "proper_noun": "pn_ids",
    "keyword": "kw_ids",
    "game_term": "gt_ids",
}
# 평가 쿼리와 같은 항목을 되돌리지 않도록 `is_eval_query` 행은 항상 뺀다.
_ID_RX = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
# 말뭉치 문장 종류별 `source_key` (이전 `TranslationRetriever`의 필터 매핑을 그대로 옮김)
SOURCE_KEYS: Mapping[str, tuple[str, ...]] = {
    "name": (
        "name", "sub_name", "back_name", "back_subname", "real_name", "real_subname",
        "real_back_name", "real_back_subname", "encounter_name", "arkham_cards_proper_noun",
    ),
    "rules": ("game_term", "text", "real_text", "back_text", "real_back_text", "keywords", "rule_reference", "rulings"),
    "flavor": ("back_flavor", "flavor"),
    "story": ("story", "arkham_cards_story", "back_flavor", "flavor"),
}  # fmt: skip
NAME_KEYS = frozenset(SOURCE_KEYS["name"])
TM_COLUMNS = [
    "id", "source_text", "target", "pn_ids", "kw_ids", "gt_ids", "pattern_ids", "source_key", "code",
    "type_code",
]  # fmt: skip
RRF_K = 60


def _id_list(ids: Iterable[str]) -> str:
    out = []
    for i in ids:
        if not _ID_RX.match(i):
            raise ValueError(f"ID 형식이 이상하다: {i!r}")
        out.append(f"'{i}'")
    return ", ".join(out)


def candidate_filter(
    term_ids: Mapping[str, Sequence[str]],
    *,
    exclude_ids: Iterable[str] = (),
    source_keys: Sequence[str] | None = None,
) -> str | None:
    """용어 ID가 하나도 없으면 None. 있으면 LanceDB `where` 절."""
    any_term = [
        f"array_has_any({ID_COLUMNS[c]}, [{_id_list(ids)}])" for c, ids in term_ids.items() if ids
    ]
    if not any_term:
        return None
    parts = ["is_eval_query = false", "(" + " OR ".join(any_term) + ")"]
    excl = list(exclude_ids)
    if excl:
        parts.append(f"id NOT IN ({_id_list(excl)})")
    if source_keys:
        parts.append("source_key IN (" + ", ".join(f"'{k}'" for k in source_keys) + ")")
    return " AND ".join(parts)


def fetch_candidates(
    tm_table,
    term_ids: Mapping[str, Sequence[str]],
    *,
    exclude_ids: Iterable[str] = (),
    source_keys: Sequence[str] | None = None,
    limit: int = 100_000,
) -> list[dict[str, Any]]:
    """배열 필터로 후보 TM 행을 읽는다. 용어가 없으면 빈 목록."""
    where = candidate_filter(term_ids, exclude_ids=exclude_ids, source_keys=source_keys)
    if where is None:
        return []
    return tm_table.search().where(where).select(TM_COLUMNS).limit(limit).to_arrow().to_pylist()


def shared_term_score(
    row: Mapping[str, Any],
    term_ids: Mapping[str, Sequence[str]],
    weights: Mapping[str, float] = TERM_WEIGHTS,
) -> float:
    """질의 용어와 TM 문서가 공유하는 용어의 가중합."""
    score = 0.0
    for cls, ids in term_ids.items():
        score += weights[cls] * len(set(ids) & set(row[ID_COLUMNS[cls]]))
    return score


def bm25_scores(
    tm_table, query_lemma: str, tm_ids: Sequence[str], limit: int | None = None
) -> dict[str, float]:
    """`source_lemma` 전문 검색 BM25 점수. 질의에 쓴 어간 열(`snowball_key`)을 공백으로 이어 넘긴다.

    후보 ID로 사전 필터를 건다. 질의 단어가 하나도 겹치지 않는 문서는 결과에 없다(점수 0으로 본다).
    """
    if not tm_ids or not query_lemma.strip():
        return {}
    res = (
        tm_table.search(query_lemma, query_type="fts")
        .where(f"id IN ({_id_list(tm_ids)})", prefilter=True)
        .select(["id", "_score"])
        .limit(limit or len(tm_ids))
        .to_arrow()
    )
    return dict(zip(res.column("id").to_pylist(), res.column("_score").to_pylist(), strict=True))


def minmax(scores: Mapping[str, float]) -> dict[str, float]:
    """0~1로 옮긴다. 값이 모두 같으면 전부 0."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-12:
        return dict.fromkeys(scores, 0.0)
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def rank_candidates(
    rows: Sequence[Mapping[str, Any]],
    term_ids: Mapping[str, Sequence[str]],
    *,
    tiebreak: Mapping[str, float] | None = None,
    tiebreak_weight: float = 0.2,
    top: int = 10,
) -> list[tuple[str, float]]:
    """용어 공유 가중합 + `tiebreak_weight` × 정규화한 동점 처리 점수. 반환: (TM ID, 점수) 상위 `top`개.

    `tiebreak_weight`는 가중치 단계(게임 용어 0.25)보다 작아야 동점 처리로만 작동한다.
    점수가 같으면 ID 순으로 정해 결과를 결정적으로 둔다.
    """
    tb = minmax(tiebreak) if tiebreak else {}
    scored = [
        (r["id"], shared_term_score(r, term_ids) + tiebreak_weight * tb.get(r["id"], 0.0))
        for r in rows
    ]
    scored.sort(key=lambda t: (-t[1], t[0]))
    return scored[:top]


def base_filter(exclude_ids: Iterable[str] = (), source_keys: Sequence[str] | None = None) -> str:
    """평가 쿼리 행·제외 id·문장 종류 필터(`tm` 테이블 열 기준)."""
    parts = ["is_eval_query = false"]
    excl = list(exclude_ids)
    if excl:
        parts.append(f"id NOT IN ({_id_list(excl)})")
    if source_keys:
        parts.append("source_key IN (" + ", ".join(f"'{k}'" for k in source_keys) + ")")
    return " AND ".join(parts)


def bm25_search(tm_table, query_lemma: str, where: str, limit: int) -> list[str]:
    """TM 전체 BM25 상위 `limit`개 id(점수 순)."""
    if not query_lemma.strip():
        return []
    res = (
        tm_table.search(query_lemma, query_type="fts")
        .where(where, prefilter=True)
        .select(["id", "_score"])
        .limit(limit)
        .to_arrow()
    )
    return res.column("id").to_pylist()


def dense_search(chunks_table, query_vector, exclude_ids: Iterable[str], limit: int) -> list[str]:
    """청크 벡터 검색. 문서마다 가장 가까운 청크로 순위를 매긴 상위 `limit`개 TM id."""
    q = chunks_table.search(query_vector).metric("cosine").select(["tm_id", "_distance"])
    excl = list(exclude_ids)
    if excl:
        q = q.where(f"tm_id NOT IN ({_id_list(excl)})", prefilter=True)
    res = q.limit(limit * 4).to_arrow()
    out: list[str] = []
    for tm_id in res.column("tm_id").to_pylist():  # 거리 오름차순
        if tm_id not in out:
            out.append(tm_id)
            if len(out) == limit:
                break
    return out


def fetch_rows(tm_table, ids: Sequence[str], where: str) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    rows = (
        tm_table.search()
        .where(f"id IN ({_id_list(ids)}) AND {where}")
        .select(TM_COLUMNS)
        .limit(len(ids))
        .to_arrow()
        .to_pylist()
    )
    return {r["id"]: r for r in rows}


def rrf(channels: Mapping[str, Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    """경로별 순위 목록 → id별 RRF 점수."""
    out: dict[str, float] = {}
    for ranked in channels.values():
        for rank, i in enumerate(ranked):
            out[i] = out.get(i, 0.0) + 1.0 / (k + rank + 1)
    return out


ELEMENT_COLUMNS: Mapping[str, str] = {"pattern": "pattern_ids", "proper_noun": "pn_ids"}


class TmPicks:
    """고른 TM(순서 유지)과 막는 조건(같은 id, 같은 원문 글자, 두 번째 이름 행)."""

    def __init__(self, rows: Mapping[str, Mapping[str, Any]], max_name_rows: int = 1) -> None:
        self.rows = rows
        self.max_name_rows = max_name_rows
        self.ids: list[str] = []
        self.by_text: dict[str, str] = {}
        self.names = 0

    def holder(self, i: str) -> str | None:
        """이미 고른 TM 중 `i`와 같은 것(같은 id 또는 같은 원문 글자)."""
        if i in self.ids:
            return i
        return self.by_text.get(self.rows[i].get("source_text"))

    def fits(self, i: str) -> bool:
        row = self.rows.get(i)
        if row is None or self.holder(i) is not None:
            return False
        return not (row.get("source_key") in NAME_KEYS and self.names >= self.max_name_rows)

    def add(self, i: str) -> None:
        self.ids.append(i)
        self.by_text[self.rows[i].get("source_text")] = i
        self.names += self.rows[i].get("source_key") in NAME_KEYS


def quota_tm(
    picks: TmPicks,
    element_lists: Mapping[str, Sequence[str]],
    freq: Mapping[str, int],
    max_tm: int,
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """요소마다 자기 목록 1위 TM을 가져간다. 반환: ({TM id: [가져간 요소]}, 상한 초과 요소, 후보 없는 요소).

    `element_lists`는 요소 키(`pattern:<id>`, `proper_noun:<id>`) → 그 요소를 가진 후보 TM id(좋은 순).
    이미 고른 TM과 같은 것이 1위면 함께 가져간다. 이름 행 제한에 걸리면 다음 후보로 간다.
    """
    taken: dict[str, list[str]] = {}
    over: list[str] = []
    empty: list[str] = []
    for el in sorted(element_lists, key=lambda e: (freq.get(e, 0), e)):  # 드문 요소부터
        top = next((i for i in element_lists[el] if i in picks.rows and (picks.holder(i) or picks.fits(i))), None)
        if top is None:
            empty.append(el)
            continue
        held = picks.holder(top)
        if held is not None:
            taken.setdefault(held, []).append(el)
        elif len(taken) < max_tm:
            picks.add(top)
            taken[top] = [el]
        else:
            over.append(el)
    return taken, over, empty


def general_tm(
    picks: TmPicks, lists: Mapping[str, Sequence[str]], max_new: int, decay: float = 0.5
) -> list[str]:
    """순위 목록들에서 `max_new`개를 탐욕 선택한다(목록 기여 1/(RRF_K+순위) × decay^이미 고른 수). 반환: 새로 고른 id."""
    rank = {name: {i: r for r, i in enumerate(ids, 1)} for name, ids in lists.items()}
    used = {name: sum(i in rk for i in picks.ids) for name, rk in rank.items()}
    cands = sorted({i for ids in lists.values() for i in ids})
    new: list[str] = []
    while len(new) < max_new:
        best, best_gain = None, 0.0
        for i in cands:
            if picks.fits(i):
                gain = sum(decay ** used[n] / (RRF_K + rk[i]) for n, rk in rank.items() if i in rk)
                if gain > best_gain:  # 같으면 id 순 앞의 것(결정적)
                    best, best_gain = i, gain
        if best is None:
            break
        picks.add(best)
        new.append(best)
        for n, rk in rank.items():
            used[n] += best in rk
    return new


def element_filter(where: str, kind: str, element_id: str) -> str:
    """`where`에 '그 요소를 가진 TM' 조건을 더한다(요소별 후보 모으기)."""
    return f"{where} AND array_has_any({ELEMENT_COLUMNS[kind]}, [{_id_list([element_id])}])"


def element_frequencies(tm_table) -> dict[str, int]:
    """요소 키(`pattern:<id>`, `proper_noun:<id>`)별 TM 행 수(평가 쿼리 행 제외). 몫 상한을 넘을 때 드문 요소를 먼저 둔다."""
    cols = list(ELEMENT_COLUMNS.values())
    rows = tm_table.search().where("is_eval_query = false").select(cols).limit(10_000_000).to_arrow().to_pylist()
    out: dict[str, int] = {}
    for row in rows:
        for kind, col in ELEMENT_COLUMNS.items():
            for e in row[col] or ():
                out[f"{kind}:{e}"] = out.get(f"{kind}:{e}", 0) + 1
    return out

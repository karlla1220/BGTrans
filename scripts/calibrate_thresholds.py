"""인코더를 바꿨을 때 검색 문턱값을 다시 정한다: 지금 모델과 같은 비율의 후보가 문턱을 넘도록 맞춘다.

    uv run python scripts/calibrate_thresholds.py --lang ko                     # 새 문턱 계산
    uv run python scripts/calibrate_thresholds.py --lang ko --write-reference '<인코더>'  # 기준 다시 재기

- 문턱값 셋은 인코더 점수에 묶여 있다: 용어 풀의 z 문턱(`RetrieveSettings.pool_min_z`, Late interaction 역방향
  MaxSim을 용어별로 보정한 값)과 관련 규칙의 Dense 유사도 문턱(`rules_min_sim`). TM 고르기는 순위만 쓴다.
- 기준(`src/retrieval/calibration_reference.json`): 기본 인코더(docs/SETUP.md 1.1절)와 지금 문턱에서 TM 원문 표본의
  후보 중 문턱을 넘은 비율. 용어는 질의마다 클래스별 점수 상위 `pool_extra`개, 규칙은 상위 `rules_top`개를 본다.
- 새 인코더로 벡터를 다시 만든 뒤(docs/SETUP.md) 돌리면, 같은 표본에서 기준 비율이 나오는 문턱(분위수)을 알려 준다.
  나온 값을 `src/retrieval/retrieve.py`의 `RetrieveSettings` 기본값에 넣는다. 라벨 없이 고르는 정도만 맞추는
  방법이라, 바꾼 뒤 번역 몇 문서로 결과를 확인한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import src.translation  # noqa: E402,F401  순환 import를 피하려고 패키지를 먼저 올린다
from src.config.settings import init_settings_with_defaults  # noqa: E402
from src.retrieval.retrieve import CLASSES, RetrieveSettings, _class_rankings  # noqa: E402
from src.translation.factory import build_retriever  # noqa: E402

REFERENCE = REPO / "src/retrieval/calibration_reference.json"


def pass_rate(values: np.ndarray, threshold: float) -> float:
    return float(np.mean(values >= threshold))


def matching_threshold(values: np.ndarray, rate: float) -> float:
    """`values` 중 `rate` 비율이 넘는 문턱(그 비율의 상위 분위수)."""
    return float(np.quantile(values, 1.0 - rate))


def sample_queries(retriever, n: int) -> list[str]:
    """TM 원문 표본(ID 순으로 고르게 뽑아 늘 같다). 이름·짧은 줄은 뺀다."""
    rows = retriever.tm_table.to_arrow().select(["id", "source_text", "source_key"]).to_pylist()
    rows = sorted(
        (r for r in rows if r["source_key"] != "name" and len(r["source_text"] or "") >= 30),
        key=lambda r: r["id"],
    )
    step = max(1, len(rows) // n)
    return [r["source_text"] for r in rows[::step][:n]]


def collect(retriever, queries: list[str], s: RetrieveSettings) -> dict[str, np.ndarray]:
    """문턱이 거르는 점수들: 클래스별 점수 상위 `pool_extra`개의 z, 규칙 설명 상위 `rules_top`개의 Dense 유사도."""
    out: dict[str, list[float]] = {c: [] for c in CLASSES if s.pool_min_z[c] is not None}
    out["rules"] = []
    ids, vecs = retriever.rule_desc
    for q in queries:
        qv = retriever.vectors(q)
        ranked = _class_rankings(retriever, qv)
        for c in out:
            if c != "rules":
                out[c] += [z for _, z in ranked[c][: s.pool_extra[c]]]
        sims = vecs @ np.asarray(qv.dense, dtype=np.float32)
        out["rules"] += sorted(sims.tolist(), reverse=True)[: s.rules_top]
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def current_thresholds(s: RetrieveSettings) -> dict[str, float]:
    t = {c: z for c, z in s.pool_min_z.items() if z is not None}
    return {**t, "rules": s.rules_min_sim}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--n", type=int, default=300, help="질의 표본 수")
    ap.add_argument("--write-reference", metavar="ENCODERS",
                    help="지금 인코더·문턱의 통과 비율을 기준으로 저장. 값은 기준을 잰 인코더 설명(모델·판)")  # fmt: skip
    args = ap.parse_args(argv)

    settings = init_settings_with_defaults([f"lang={args.lang}"])
    s = RetrieveSettings(target_lang=args.lang)
    retriever = build_retriever(settings, s)
    queries = sample_queries(retriever, args.n)
    values = collect(retriever, queries, s)
    thresholds = current_thresholds(s)
    rates = {k: pass_rate(values[k], thresholds[k]) for k in values}

    if args.write_reference:
        REFERENCE.write_text(
            json.dumps({"encoders": args.write_reference, "lang": args.lang, "queries": len(queries), "thresholds": thresholds,
                        "pass_rate": rates}, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )  # fmt: skip
        print(f"기준 저장: {REFERENCE} {rates}")
        return 0

    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    print(f"질의 {len(queries)}개 (기준 {ref['queries']}개, {ref['lang']})")
    print(f"{'문턱':<10} {'지금 값':>8} {'지금 통과':>9} {'기준 통과':>9} {'새 값':>8}")
    for k, v in values.items():
        new = matching_threshold(v, ref["pass_rate"][k])
        print(f"{k:<10} {thresholds[k]:>8.3f} {rates[k]:>9.3f} {ref['pass_rate'][k]:>9.3f} {new:>8.3f}")
    print("새 값을 RetrieveSettings의 pool_min_z(keyword, game_term)와 rules_min_sim에 넣는다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

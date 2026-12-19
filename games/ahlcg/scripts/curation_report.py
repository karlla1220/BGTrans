"""대상 언어에서 전처리가 대치하지 못하는 용어(특성·능력 키워드·고유명사)를 세고 다음 할 일을 알려 준다.

    uv run python games/ahlcg/scripts/curation_report.py --lang ko [--examples 5]

파일만 읽는다(LLM 호출 없음). `bootstrap.sh` 마지막에 돈다. 상태:
- 확정: 공식 번역이 하나(문자열)이거나 사람이 확정한 것(`[선택, …, "__CURATED__"]`). 전처리가 이것만 쓴다.
- 공식 갈림: 공식 번역이 여럿이라 후보 목록으로 남은 것(`metadata.votes`에 2개 이상). 사람이 하나를 고른다.
- 후보만: 확정 안 된 후보 목록(LLM 후보 등).
- 번역 없음: 공식 번역도 후보도 없다. 후보를 만든 뒤 확정한다.
고유명사는 공식 번역이 갈리면 다수결로 하나를 고르므로 확정으로 세고, 갈린 수는 따로 보인다. 게임 프로필
`term_scope.proper_noun`(예: 조우 세트·팩)으로 나누면 범위마다 그 범위의 공식 번역을 쓰므로, 같은 범위 안에서도
갈린 이름만 사람이 고른다(`proper_nouns.json`에 확정값과 `metadata.override`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.core.games import local_data_dir  # noqa: E402
from src.data_generation.keywords import CURATED_FLAG  # noqa: E402

DATA = REPO / "games/ahlcg/data"
STATES = ("확정", "공식 갈림", "후보만", "번역 없음")


def state(item: dict, lang: str) -> str:
    v = item.get("translations", {}).get(lang)
    if isinstance(v, str) and v:
        return "확정"
    if isinstance(v, list) and len(v) > 1 and v[-1] == CURATED_FLAG:
        return "확정"
    if isinstance(v, list) and v:
        votes = (item.get("metadata") or {}).get("votes", {}).get(lang) or {}
        return "공식 갈림" if len(votes) > 1 else "후보만"
    return "번역 없음"


def report(items: list[dict], lang: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for x in items:
        out[state(x, lang)].append(x["source_text"])
    return out


def proper_nouns(generated: list[dict], curation: list[dict], lang: str) -> list[dict]:
    """생성(공식) 위에 큐레이션 확정값을 얹은 상태. 공식 문자열이 있으면 공식이 이긴다(전처리와 같다)."""
    cur = {c["id"]: c for c in curation}
    out = []
    for g in generated:
        if state(g, lang) == "확정":
            out.append(g)
        else:
            c = cur.get(g["id"])
            out.append(c if c is not None and state(c, lang) != "번역 없음" else g)
    return out


def same_scope_split(item: dict, lang: str, keys: list[str]) -> bool:
    """범위(`keys` 중 값이 있는 첫 키)를 나눠도 한 범위 안에 공식 번역이 둘 이상인가."""
    uses = ((item.get("metadata") or {}).get("scoped") or {}).get(lang) or []
    texts: dict[tuple[str, object], set[str]] = defaultdict(set)
    for u in uses:
        key = next((k for k in keys if u.get(k)), None)
        texts[(key, u.get(key) if key else None)].add(u["text"])
    return not keys or not uses or any(len(t) > 1 for t in texts.values())


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args(argv)
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    generated = load(data / "generated/card_pairs/proper_nouns_final.json")
    profile = load(DATA.parent / "profile.json")
    keys = list((profile.get("term_scope") or {}).get("proper_noun") or [])
    curation = load(DATA / "proper_nouns.json")
    decided = {c["id"] for c in curation if ((c.get("metadata") or {}).get("override") or {}).get(args.lang)}
    split = [
        g for g in generated
        if len((g.get("metadata") or {}).get("votes", {}).get(args.lang) or {}) > 1 and g["id"] not in decided
    ]  # fmt: skip
    pn_split = [
        f"{g['source_text']} ({' / '.join(f'{t} {n}' for t, n in sorted(v.items(), key=lambda kv: -kv[1]))})"
        for g in split
        if same_scope_split(g, args.lang, keys) and (v := g["metadata"]["votes"][args.lang])
    ]
    files = {
        "특성 (traits.json)": load(DATA / "traits.json"),
        "능력 키워드 (ability_keywords.json)": load(DATA / "ability_keywords.json"),
        "고유명사 (공식 + proper_nouns.json)": proper_nouns(generated, curation, args.lang),
    }
    todo = 0
    print(f"\n용어 큐레이션 상태 ({args.lang})")
    for name, items in files.items():
        r = report(items, args.lang)
        print(f"- {name}: " + ", ".join(f"{s} {len(r[s])}" for s in STATES))
        for s in STATES[1:]:
            if r[s]:
                todo += len(r[s])
                print(f"    {s}: {', '.join(r[s][: args.examples])}{' …' if len(r[s]) > args.examples else ''}")
    if keys and len(split) > len(pn_split):
        print(f"- 고유명사 공식 번역이 범위({', '.join(keys)})마다 다름: {len(split) - len(pn_split)}개는 범위별 번역을 씀")
    if pn_split:
        where = "같은 범위 안에서 " if keys else ""
        print(f"- 고유명사 공식 번역이 {where}갈림(다수결로 골랐음, 필요하면 proper_nouns.json에서 override) "
              f"{len(pn_split)}: {', '.join(pn_split[: args.examples])}{' …' if len(pn_split) > args.examples else ''}")  # fmt: skip
    if todo:
        print(
            "\n확정 안 된 용어는 번역 때 대치되지 않고 모델이 옮깁니다. 채우는 순서(docs/CURATION.md):\n"
            f"  1. 후보 만들기(LLM 비용): PROPOSE=1 games/ahlcg/scripts/bootstrap.sh {args.lang}  또는 docs/QUICKSTART.md 2절의 propose_* 명령\n"
            f"  2. 확정: python -m src.data_generation.keywords curate --lang {args.lang} --file games/ahlcg/data/<파일>\n"
            f"  3. 다시 적재: scripts/build_term_tokens.py, build_term_desc_dense.py, build_lancedb.py --lang {args.lang}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

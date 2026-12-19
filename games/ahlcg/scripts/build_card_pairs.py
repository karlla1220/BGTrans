"""카드·캠페인 원본에서 원문-번역 짝, TM, 고유명사 파일을 만든다(언어 무관).

    uv run python games/ahlcg/scripts/build_card_pairs.py [--arkhamdb DIR] [--arkhamcards DIR] [--out DIR] [--langs ko,de] \\
        [--alias arkhamcards:vi=vn] [--curation games/ahlcg/data/traits.json] [--update-curation]

기본 경로는 docs/DATA.md를 따른다: 입력 `$DATA/external/`, 출력 `$DATA/generated/card_pairs/`,
특성 큐레이션 `games/ahlcg/data/traits.json`(git 제외. 없으면 저장소의 확정값 `traits_curated.json`에서 시작한다,
`export_public_curation.py`가 만든다). 저장소 `games/ahlcg/data/overlays/*.jsonl`(비공식 번역 덧씌움)은 늘 읽는다. 출력 디렉터리에 `manifest.json`(입력 커밋·해시, 인자, 시각)을 쓴다.

출력(<out>/): pairs.jsonl(짝 전체, 상태 포함), translation_memory_final.json, proper_nouns_final.json,
keywords_prep.json(카드 특성, `[[...]]` 대치 대상),
coverage.json(언어·출처·필드·면별 번역 상태 집계). 앞의 두 json은 기존 형식이라 build_lancedb가 읽는다.
--langs를 주지 않으면 두 원본에 있는 언어를 모두 쓴다. 언어 코드가 원본마다 다르면 --alias로 맞춘다
(예: ArkhamCards의 vi를 vn으로).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.card_pairs import (  # noqa: E402
    Pair,
    apply_overlays,
    arkhamcards_langs,
    arkhamcards_po_pairs,
    arkhamdb_card_pairs,
    arkhamdb_langs,
    arkhamdb_meta_pairs,
    merge_trait_curation,
    pair_record,
    proper_noun_items,
    tm_items,
    trait_items,
)
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402


def renamed(pairs: list[Pair], alias: dict[str, str]) -> list[Pair]:
    if not alias:
        return pairs
    out = []
    for p in pairs:
        out.append(Pair(p.id, p.source, p.key, p.field, p.side, p.en,
                        {alias.get(k, k): v for k, v in p.translations.items()},
                        {alias.get(k, k): v for k, v in p.status.items()}, p.metadata))  # fmt: skip
    return out


def coverage(pairs: list[Pair], langs: list[str]) -> dict:
    c: dict[str, Counter] = {}
    for p in pairs:
        for lang in langs:
            st = p.status.get(lang, "missing")
            group = f"{lang}|{p.source}|{p.field}|{p.side or '-'}"
            c.setdefault(group, Counter())[st] += 1
    return {k: dict(v) for k, v in sorted(c.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = local_data_dir("ahlcg")
    ap.add_argument("--arkhamdb", type=Path, default=data / "external/arkhamdb-json-data")
    ap.add_argument("--arkhamcards", type=Path, default=data / "external/arkham-cards-data")
    ap.add_argument("--out", type=Path, default=data / "generated/card_pairs")
    ap.add_argument("--langs", default=None, help="쉼표로 구분한 언어 코드(기본: 원본에 있는 전체)")
    ap.add_argument("--curation", type=Path, default=game_data_dir() / "traits.json",
                    help="특성 큐레이션 파일(저장소 data/). 있으면 확정값을 보존해 병합한다")  # fmt: skip
    ap.add_argument("--update-curation", action="store_true",
                    help="병합 결과를 큐레이션 파일에 다시 쓴다(새 특성·후보 추가, 확정값은 그대로)")  # fmt: skip
    ap.add_argument("--alias", action="append", default=[], help="원본:원본코드=공통코드, 예 arkhamcards:vi=vn")
    ap.add_argument("--overlay", action="append", type=Path, default=[],
                    help="다른 출처 번역 덧씌움 jsonl({key, field, lang, text, source}). 저장소 games/<game>/data/overlays/*.jsonl은 늘 읽는다")  # fmt: skip
    ap.add_argument("--curation-seed", type=Path, default=game_data_dir() / "traits_curated.json",
                    help="--curation 파일이 없을 때 쓸 특성 큐레이션(확정값만, 저장소에 둔다)")  # fmt: skip
    args = ap.parse_args(argv)
    repo_overlays = sorted((game_data_dir() / "overlays").glob("*.jsonl"))
    args.overlay = repo_overlays + [p for p in args.overlay if p.resolve() not in {r.resolve() for r in repo_overlays}]

    alias: dict[str, dict[str, str]] = {"arkhamdb": {}, "arkhamcards": {}}
    for a in args.alias:
        src, rest = a.split(":", 1)
        k, v = rest.split("=", 1)
        alias[src][k] = v
    db_langs, ac_langs = arkhamdb_langs(args.arkhamdb), arkhamcards_langs(args.arkhamcards)
    common = sorted({alias["arkhamdb"].get(x, x) for x in db_langs} | {alias["arkhamcards"].get(x, x) for x in ac_langs})
    langs = args.langs.split(",") if args.langs else common
    inv = {src: {v: k for k, v in m.items()} for src, m in alias.items()}
    db_use = [inv["arkhamdb"].get(x, x) for x in langs if inv["arkhamdb"].get(x, x) in db_langs]
    ac_use = [inv["arkhamcards"].get(x, x) for x in langs if inv["arkhamcards"].get(x, x) in ac_langs]

    card_pairs, conflicts = arkhamdb_card_pairs(args.arkhamdb, db_use)
    card_pairs = renamed(card_pairs, alias["arkhamdb"])
    overlays = [json.loads(line) for path in args.overlay for line in path.read_text(encoding="utf-8").splitlines() if line]
    if args.langs:
        overlays = [r for r in overlays if r["lang"] in langs]
    else:
        langs = sorted(set(langs) | {r["lang"] for r in overlays})
    card_pairs, overlay_report = apply_overlays(card_pairs, overlays)
    if overlays:
        print(f"덧씌움 {len(overlays)}: {overlay_report}")
    pairs = (card_pairs
             + renamed(arkhamdb_meta_pairs(args.arkhamdb, db_use), alias["arkhamdb"])
             + renamed(arkhamcards_po_pairs(args.arkhamcards, ac_use), alias["arkhamcards"]))  # fmt: skip
    ids = Counter(p.id for p in pairs)
    if dup := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"짝 id가 겹친다: {len(dup)}개")
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "pairs.jsonl", "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(pair_record(p), ensure_ascii=False) + "\n")
    tm = tm_items(pairs, langs)
    pn = proper_noun_items(pairs, langs)
    traits = trait_items(pairs, langs)
    existing = args.curation if args.curation.exists() else args.curation_seed
    if existing.exists():
        traits, merge_report = merge_trait_curation(traits, json.loads(existing.read_text(encoding="utf-8")))
        if args.update_curation:
            args.curation.write_text(json.dumps(traits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.out / "keywords_merge_report.json").write_text(
            json.dumps(merge_report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"큐레이션 병합: 보존 {merge_report['kept_curated']}, 새 후보 {len(merge_report['new_candidates'])}, "
              f"원본에 없어 보존 {len(merge_report['kept_not_in_source'])}, 버림 {len(merge_report['dropped'])}")  # fmt: skip
    elif args.update_curation:  # 큐레이션이 하나도 없을 때: 후보로 새로 쓴다
        args.curation.write_text(json.dumps(traits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"큐레이션 파일 새로 씀: {args.curation} ({len(traits)}개)")
    (args.out / "keywords_prep.json").write_text(json.dumps(traits, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "translation_memory_final.json").write_text(json.dumps(tm, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "proper_nouns_final.json").write_text(json.dumps(pn, ensure_ascii=False, indent=1), encoding="utf-8")
    cov = {"conflicts": conflicts, "by_group": coverage(pairs, langs)}
    (args.out / "coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"번역 충돌(같은 코드에 다른 카드) {len(conflicts)}: {conflicts[:3]}")
    print(f"langs {langs}\npairs {len(pairs)} (arkhamdb_card {sum(p.source == 'arkhamdb_card' for p in pairs)}, "
          f"arkhamdb_meta {sum(p.source == 'arkhamdb_meta' for p in pairs)}, "
          f"arkhamcards_po {sum(p.source == 'arkhamcards_po' for p in pairs)})\ntm {len(tm)}, proper nouns {len(pn)}, traits {len(traits)}")  # fmt: skip
    write_manifest(
        args.out, script="games/ahlcg/scripts/build_card_pairs.py", args=vars(args),
        inputs=[args.arkhamdb, args.arkhamcards, *args.overlay, *([existing] if existing.exists() else [])],
        outputs={"pairs.jsonl": len(pairs), "translation_memory_final.json": len(tm),
                 "proper_nouns_final.json": len(pn), "keywords_prep.json": len(traits), "langs": langs},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

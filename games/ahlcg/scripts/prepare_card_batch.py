"""공식 번역이 없는 카드 칸을 번역 입력 파일로 만든다(ArkhamDB 영어 + 대상 언어 번역 기준).

    uv run python games/ahlcg/scripts/prepare_card_batch.py --cycle tfa --lang ko [--out DIR]

- 사이클 폴더(`pack/<cycle>/*.json`)의 카드 중 대상 언어 번역이 없는 칸(번역이 비었거나 대상 언어 글자가 없음)이 있는 카드만 넣는다.
- 파일(문서) 단위: 조우 카드는 조우 세트(`encounter_code`), 플레이어 카드는 팩. 한 파일은 순서대로 번역된다(`BatchTranslator`).
- 카드는 영어 칸을 그대로 두고 `translate_fields`(번역할 칸), `official`({칸: 공식 번역}, 문서 안 TM 후보)을 더한다.
  공식 이름이 있으면 `real_name`에 영어, `name`에 공식 이름을 둔다(이름 칸은 번역하지 않고 문맥에 쓴다).
  번역할 칸이 없는 같은 문서 카드의 공식 번역은 첫 카드의 `document_official`에 넣는다.
- `--overlay`: ArkhamDB에 없는 언어의 다른 출처 번역(일본어 팬 번역 PDF 등). ArkhamDB 번역이 먼저다.
- 출력: `--out`(기본 `$DATA/card_translation/<lang>/<cycle>/input/`)에 `<팩>__<조우 세트>.json`과 `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from src.core.games import local_data_dir

FIELDS = ("name", "subname", "back_name", "text", "flavor", "traits", "back_text", "back_flavor")
BODY = ("text", "flavor", "back_text", "back_flavor")
LATIN = re.compile(r"[A-Za-z]")
# 대상 언어 글자(번역됐는지 판단). 없는 언어는 --target-script로 준다
TARGET_SCRIPTS = {
    "ko": r"[가-힣]",
    "zh": r"[\u4e00-\u9fff]",
    "zh-cn": r"[\u4e00-\u9fff]",
    "ja": r"[\u3040-\u30ff\u4e00-\u9fff]",
    "ru": r"[\u0400-\u04ff]",
    "uk": r"[\u0400-\u04ff]",
}


def has_target(value: str | None, target_rx: re.Pattern) -> bool:
    return bool(value) and bool(target_rx.search(value))


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cycle", required=True, help="ArkhamDB pack 폴더 이름(예: tfa)")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--arkhamdb", type=Path, default=data / "external/arkhamdb-json-data")
    ap.add_argument(
        "--target-script", help="대상 언어 글자 정규식(번역 여부 판단). 기본은 TARGET_SCRIPTS[lang]"
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--overlay", action="append", type=Path, default=[],
                    help="다른 출처 번역 덧씌움 jsonl({key, field, lang, text}), 예 generated/ja_fan_pdf/overlay.jsonl. "
                         "ArkhamDB 번역이 없는 칸에서 이미 있는 번역으로 다룬다(번역하지 않고 문맥·문서 안 TM에 쓴다)")  # fmt: skip
    ap.add_argument("--overlay-as-tm", action="store_true",
                    help="덧씌움의 본문·플레이버는 기존 번역으로 치지 않고 번역한다. 덧씌움은 같은 칸의 공식 예시(문서 안 TM)와 "
                         "카드 문맥으로만 쓴다(팬 번역의 구조 손상·옛 판본을 ArkhamDB 원문 기준으로 바로잡으며 표현은 따른다). "
                         "이름·특성은 그대로 기존 번역으로 친다")  # fmt: skip
    args = ap.parse_args(argv)
    out = args.out or data / f"card_translation/{args.lang}/{args.cycle}/input"
    out.mkdir(parents=True, exist_ok=True)
    if not (args.target_script or args.lang in TARGET_SCRIPTS):
        raise SystemExit(f"{args.lang}: --target-script가 필요하다(TARGET_SCRIPTS에 없는 언어)")
    target_rx = re.compile(args.target_script or TARGET_SCRIPTS[args.lang])
    extra: dict[str, dict[str, str]] = {}  # 카드 코드 → {칸: 번역} (덧씌움)
    for path in args.overlay:
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r["lang"] == args.lang:
                extra.setdefault(r["key"], {})[r["field"]] = r["text"]
    docs: dict[str, list[dict]] = {}
    official_rest: dict[str, list[dict]] = {}
    counts: Counter = Counter()
    for f in sorted((args.arkhamdb / "pack" / args.cycle).glob("*.json")):
        tr_path = args.arkhamdb / "translations" / args.lang / "pack" / args.cycle / f.name
        tr = (
            {c["code"]: c for c in json.loads(tr_path.read_text(encoding="utf-8"))}
            if tr_path.exists()
            else {}
        )
        for card in json.loads(f.read_text(encoding="utf-8")):
            t = {
                **extra.get(card["code"], {}),
                **{k: v for k, v in tr.get(card["code"], {}).items() if has_target(v, target_rx)},
            }
            doc = f"{f.stem}__{card.get('encounter_code') or 'player'}"
            # --overlay-as-tm: 본문 칸의 "이미 번역됨" 판단은 ArkhamDB 번역만 본다(덧씌움은 예시로만)
            done = t
            if args.overlay_as_tm:
                arkhamdb_only = {
                    k: v for k, v in tr.get(card["code"], {}).items() if has_target(v, target_rx)
                }
                done = {k: v for k, v in t.items() if k not in BODY or k in arkhamdb_only}
            todo = [
                k
                for k in FIELDS
                if card.get(k) and LATIN.search(card[k]) and not has_target(done.get(k), target_rx)
            ]
            official = {k: t[k] for k in BODY if card.get(k) and has_target(t.get(k), target_rx)}
            if not todo:
                official_rest.setdefault(doc, []).extend(
                    {"code": card["code"], "field": k, "en": card[k], "target": v}
                    for k, v in official.items()
                )
                continue
            row = dict(card)
            if has_target(t.get("name"), target_rx):
                row["real_name"], row["name"] = card["name"], t["name"]
            row["translate_fields"] = todo
            row["official"] = official
            docs.setdefault(doc, []).append(row)
            counts.update(todo)
    summary = {"cycle": args.cycle, "lang": args.lang, "fields": dict(counts), "documents": {}}
    for doc, cards in sorted(docs.items()):
        if official_rest.get(doc):
            cards[0]["document_official"] = official_rest[doc]
        (out / f"{doc}.json").write_text(
            json.dumps(cards, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        summary["documents"][doc] = {"cards": len(cards), "fields": sum(len(c["translate_fields"]) for c in cards),
                                     "official_context": len(official_rest.get(doc, []))}  # fmt: skip
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

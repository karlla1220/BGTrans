"""번역 결과를 ArkhamDB 번역 자료 형식(`arkhamdb-json-data/translations/<lang>/`)으로 내보낸다.

    uv run python games/ahlcg/scripts/export_arkhamdb_translations.py --lang ja --results DIR [--results DIR ...] \\
        [--overlay FILE] [--meta-results DIR] [--out DIR]

ArkhamDB에 없는 언어(일본어 등)를 ArkhamDB 번역을 읽는 도구(ArkhamHorror 포크의 import-card-translations.cjs 등)에서
그대로 쓰게 한다.

- 카드: `pack/<사이클>/<파일>.json`의 카드마다 번역된 칸을 `{code, name, subname, traits, text, flavor, back_name,
  back_text, back_flavor}`로 `translations/<lang>/pack/<사이클>/<파일>.json`에 쓴다. 번역이 하나도 없는 카드는 뺀다.
  칸 값의 우선순위: ArkhamDB 번역 > `--overlay`(다른 출처 번역, 예 팬 번역 PDF) > `--results`(BGTrans 결과 JSONL).
- 메타: `cycles.json`, `packs.json`, `encounters.json`은 `--meta-results`(id가 `<종류>:<코드>.name`인 BGTrans 결과),
  `types.json`, `factions.json`, `subtypes.json`은 `games/ahlcg/data/card_meta_names.json`의 언어 값. 없는 항목은 뺀다.
- 오류 항목(번역 없음)이 있는 결과는 그 칸을 내보내지 않고 센다.
- 출력 `--out`(기본 `$DATA/generated/arkhamdb_translations/<lang>/`): `translations/<lang>/…`, `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.translation.preprocess import load_preprocess_config  # noqa: E402

FIELDS = ("name", "subname", "traits", "text", "flavor", "back_name", "back_text", "back_flavor")
META_FROM_RESULTS = ("cycles", "packs", "encounters")
META_FROM_DATA = ("types", "factions", "subtypes")


def read_results(dirs: list[Path]) -> tuple[dict[str, dict[str, str]], Counter]:
    """결과 JSONL(폴더면 그 아래 모든 *.jsonl) → 카드 코드 → {칸: 번역}. 같은 칸이 여럿이면 먼저 읽은 것."""
    out: dict[str, dict[str, str]] = {}
    stats: Counter = Counter()
    files = [f for d in dirs for f in (sorted(d.rglob("*.jsonl")) if d.is_dir() else [d])]
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") or not r.get("translated_text"):
                stats["error_or_empty"] += 1
                continue
            out.setdefault(r["target_key"], {}).setdefault(r["target_field"], r["translated_text"])
            stats["fields"] += 1
    return out, stats


# 원어 병기 `訳語<English>`(BGTrans 후처리·팬 번역)와 HTML 표시(<b>, </i>)를 가른다(preprocess._SOURCE_NOTE_RX와 같은 규칙)
NOTE_RX = re.compile(
    r"(?<!<)<(?!/?(?:b|i|u|em|strong|cite|br|p|span|sup|sub|center|hr|ul|ol|li|blockquote|ruby|rt)\b)([A-Za-z][^<>]*)>"
)


def annotation_bases(lang: str) -> dict[str, list[str]]:
    """영어(소문자) → 그 영어의 확정 번역들(긴 것부터): 루비의 바탕 글자를 찾는 데 쓴다."""
    cfg = load_preprocess_config(
        game_data_dir(),
        local_data_dir("ahlcg")
        / "generated",
    )
    out: dict[str, set[str]] = {}
    maps = (cfg.get_proper_noun_mapping(lang), cfg.get_keyword_mapping(lang),
            {k: v for k, (v, _) in cfg.get_ability_keyword_mapping(lang).items()})  # fmt: skip
    for m in maps:
        for en, tgt in m.items():
            out.setdefault(en.lower(), set()).add(tgt)
    return {k: sorted(v, key=len, reverse=True) for k, v in out.items()}


def result_name_bases(dirs: list[Path]) -> dict[str, set[str]]:
    """BGTrans 결과의 이름 칸(영어 → 번역): 문서에서 정한 이름(부제 등)도 병기되므로 루비 바탕 후보에 더한다."""
    out: dict[str, set[str]] = {}
    for d in dirs:
        for f in sorted(d.rglob("*.jsonl")) if d.is_dir() else [d]:
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line) if line.strip() else None
                if (
                    r
                    and r.get("target_field") in ("name", "subname", "back_name")
                    and r.get("translated_text")
                ):
                    out.setdefault(r["en_text"].strip().lower(), set()).add(
                        r["translated_text"].strip()
                    )
    return out


def convert_annotations(text: str, style: str, bases: dict[str, list[str]], stats: Counter) -> str:
    """`訳語<English>` → ruby: `<ruby>訳語<rt>English</rt></ruby>`, fullwidth: `訳語＜English＞`, keep: 그대로.
    ruby의 바탕은 바로 앞 `[[…]]`, 아니면 그 영어의 확정 번역 중 앞 글자가 그것으로 끝나는 것. 못 찾으면 전각 꺾쇠."""
    if style == "keep":
        return text
    out, pos = [], 0
    for m in NOTE_RX.finditer(text):
        en, before = m.group(1), text[pos : m.start()]
        if style == "fullwidth":
            out += [before, f"＜{en}＞"]
        else:
            base = None
            if before.endswith("]]") and "[[" in before:
                base = before[before.rindex("[[") :]
            else:
                base = next((b for b in bases.get(en.lower(), ()) if before.endswith(b)), None)
            if base:
                out += [before[: len(before) - len(base)], f"<ruby>{base}<rt>{en}</rt></ruby>"]
                stats["ruby"] += 1
            else:
                out += [before, f"＜{en}＞"]
                stats["ruby_no_base"] += 1
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--arkhamdb", type=Path, default=data / "external/arkhamdb-json-data")
    ap.add_argument(
        "--results",
        action="append",
        type=Path,
        default=[],
        help="BGTrans 결과 JSONL 파일 또는 폴더",
    )
    ap.add_argument(
        "--overlay", action="append", type=Path, default=[], help="다른 출처 번역 덧씌움 jsonl"
    )
    ap.add_argument("--meta-results", type=Path, help="사이클·팩·조우 세트 이름 번역 결과 폴더")
    ap.add_argument("--meta-names", type=Path, default=game_data_dir() / "card_meta_names.json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--overlay-only-missing", action="store_true",
                    help="덧씌움은 BGTrans 결과가 없는 칸에만 쓴다(덧씌움을 예시로 삼아 다시 번역했을 때)")  # fmt: skip
    ap.add_argument("--annotation", choices=("ruby", "fullwidth", "keep"), default="keep",
                    help="원어 병기 訳語<English>의 표기: ruby(<ruby>訳語<rt>English</rt></ruby>), fullwidth(＜English＞), keep")  # fmt: skip
    args = ap.parse_args(argv)
    out = (
        (args.out or data / "generated/arkhamdb_translations" / args.lang)
        / "translations"
        / args.lang
    )

    machine, stats = read_results(args.results)
    overlay: dict[str, dict[str, str]] = {}
    for path in args.overlay:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and (r := json.loads(line))["lang"] == args.lang:
                overlay.setdefault(r["key"], {})[r["field"]] = r["text"]

    src_counts: Counter = Counter()
    ann_stats: Counter = Counter()
    bases: dict[str, list[str]] = {}
    if args.annotation == "ruby":
        merged = {k: set(v) for k, v in annotation_bases(args.lang).items()}
        for k, v in result_name_bases(args.results).items():
            merged.setdefault(k, set()).update(v)
        # 덧씌움(팬 번역)의 이름·부제·뒷면 이름도: 본문이 다른 카드의 부제를 가리킬 때(<i>(少々社交的すぎる)</i>)
        en_names = {
            c["code"]: c
            for f in (args.arkhamdb / "pack").rglob("*.json")
            for c in json.loads(f.read_text(encoding="utf-8"))
        }
        for code, fields in overlay.items():
            for fld in ("name", "subname", "back_name"):
                if fields.get(fld) and (en_names.get(code) or {}).get(fld):
                    merged.setdefault(en_names[code][fld].strip().lower(), set()).add(
                        fields[fld].strip()
                    )
        bases = {k: sorted(v, key=len, reverse=True) for k, v in merged.items()}
    cards_out = 0
    files: list[tuple[Path, list[dict]]] = []  # (상대 경로, 영어 카드들)
    entries: dict[str, dict] = {}
    for f in sorted((args.arkhamdb / "pack").rglob("*.json")):
        rel = f.relative_to(args.arkhamdb / "pack")
        tr_path = args.arkhamdb / "translations" / args.lang / "pack" / rel
        official = (
            {c["code"]: c for c in json.loads(tr_path.read_text(encoding="utf-8"))}
            if tr_path.exists()
            else {}
        )
        cards = json.loads(f.read_text(encoding="utf-8"))
        files.append((rel, cards))
        for card in cards:
            code, entry = card["code"], {"code": card["code"]}
            for fld in FIELDS:
                if not card.get(fld):
                    continue
                order = (("arkhamdb", official.get(code, {})), ("overlay", overlay.get(code, {})),
                         ("bgtrans", machine.get(code, {})))  # fmt: skip
                if args.overlay_only_missing:
                    order = (order[0], order[2], order[1])
                for name, source in order:
                    if source.get(fld):
                        entry[fld] = convert_annotations(
                            source[fld], args.annotation, bases, ann_stats
                        )
                        src_counts[name] += 1
                        break
            entries[code] = entry
    # 재판 카드(duplicate_of): ArkhamDB 영어는 원판과 달라진 칸만 둔다. 빈 칸은 원판 번역으로 채운다
    # (ArkhamDB 한국어 번역과 같은 방식. 달라진 칸만 두면 원판을 따라가지 않는 도구에서 영어가 남는다)
    en_cards = {c["code"]: c for _, cards in files for c in cards}
    reprints_filled = 0
    for code, card in en_cards.items():
        orig = entries.get(card.get("duplicate_of") or "")
        if orig:
            filled = {k: v for k, v in orig.items() if k != "code" and k not in entries[code]}
            if filled:
                entries[code] = {
                    "code": code,
                    **{k: v for k, v in {**filled, **entries[code]}.items() if k != "code"},
                }
                reprints_filled += 1
    for rel, cards in files:
        rows = [entries[c["code"]] for c in cards if len(entries[c["code"]]) > 1]
        if rows:
            (out / "pack" / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / "pack" / rel).write_text(
                json.dumps(rows, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
            )
            cards_out += len(rows)

    meta_counts: dict[str, int] = {}
    meta_machine, _ = read_results([args.meta_results]) if args.meta_results else ({}, Counter())
    manual = json.loads(args.meta_names.read_text(encoding="utf-8")).get(args.lang, {})
    for kind in (*META_FROM_RESULTS, *META_FROM_DATA):
        rows = []
        for x in json.loads((args.arkhamdb / f"{kind}.json").read_text(encoding="utf-8")):
            name = (meta_machine.get(f"{kind}:{x['code']}", {}).get("name") if kind in META_FROM_RESULTS
                    else manual.get(kind, {}).get(x["code"]))  # fmt: skip
            if name:
                rows.append({"code": x["code"], "name": name})
        meta_counts[kind] = len(rows)
        if rows:
            (out / f"{kind}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
            )

    print(
        f"cards {cards_out}, fields by source {dict(src_counts)}, results {dict(stats)}, meta {meta_counts} -> {out}"
    )
    write_manifest(
        out.parent.parent, script="games/ahlcg/scripts/export_arkhamdb_translations.py", args=vars(args),
        inputs=[args.arkhamdb, *args.results, *args.overlay, *([args.meta_results] if args.meta_results else []), args.meta_names],
        outputs={"cards": cards_out, "fields_by_source": dict(src_counts), "results": dict(stats),
                 "annotations": dict(ann_stats), "meta": meta_counts, "reprints_filled": reprints_filled},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

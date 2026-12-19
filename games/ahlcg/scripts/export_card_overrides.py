"""번역 결과(JSONL)를 ArkhamHorror `frontend/translation-overrides/<lang>.json` 형식으로 내보낸다.

    uv run python games/ahlcg/scripts/export_card_overrides.py --results DIR [--results DIR2 ...] --out ko.json [--base ko.json]

- 입력: `bgtrans cli=translate`가 쓴 JSONL(카드 데이터, `target_key` = 카드 코드, `target_field` = 칸).
  여러 폴더·파일을 받는다(사이클마다 돌린 결과를 합친다). 오류 항목이나 빈 번역은 멈춘다.
- 출력: 카드 코드 순 `[{"code": ..., <칸>: <번역>, ...}]`. 카드 이름·특성처럼 공식 번역이 있어 번역하지 않은 칸은 넣지 않는다
  (ArkhamHorror 가져오기 스크립트가 공식 번역 위에 이 파일을 덮는다).
- `--base`: 기존 덮어쓰기 파일에 합친다. 기존 항목은 자리와 다른 칸을 그대로 두고 우리 칸만 덮거나 더한다.
  새 카드는 뒤에 코드 순으로 붙는다. 값이 바뀐 기존 칸은 하나씩 출력한다. `--keep-base`면 기존 값이 있는 칸은 그대로 둔다.
- `--keep-from`: 사람이 넣은 값이 있는 덮어쓰기 파일(예: 기계 번역을 넣기 전 판, `git show <커밋>:…/ko.json`).
  기존 칸 값이 이 파일의 값과 같으면 덮지 않는다. 기계 번역 칸은 새 결과로 바꾸고 사람 번역만 지킬 때 쓴다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("name", "subname", "back_name", "text", "flavor", "traits", "back_text", "back_flavor")


def merge_into(
    base: list[dict],
    ours: list[dict],
    keep_base: bool = False,
    keep_values: set[tuple[str, str, str]] | None = None,
) -> list[dict]:
    """기존 항목은 그대로 두고 우리 칸만 덮거나 더한다. 바뀐 칸과 개수를 출력한다.

    `keep_base`면 기존 값이 있는 칸은 덮지 않는다(사람이 넣은 번역을 기계 번역이 덮지 않게).
    `keep_values`의 (코드, 칸, 값)과 같은 기존 칸도 덮지 않는다."""
    out = [dict(r) for r in base]
    index = {r["code"]: r for r in out}
    added_cards = added_fields = replaced = kept = 0
    for row in ours:
        cur = index.get(row["code"])
        if cur is None:
            out.append(dict(row))
            added_cards += 1
            continue
        for k, v in row.items():
            if k == "code" or cur.get(k) == v:
                continue
            if k in cur and (keep_base or (row["code"], k, cur[k]) in (keep_values or set())):
                kept += 1
                continue
            if k in cur:
                replaced += 1
                print(f"  바뀜 {row['code']}.{k}: {cur[k]!r} → {v!r}")
            else:
                added_fields += 1
            cur[k] = v
    print(
        f"기존 {len(base)}장에 새 카드 {added_cards}장, 기존 카드에 칸 추가 {added_fields}개, 바뀐 칸 {replaced}개, 기존 값을 지킨 칸 {kept}개"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results", type=Path, action="append", required=True, help="JSONL 파일 또는 폴더"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-base", action="store_true", help="기존 값이 있는 칸은 덮지 않는다")
    ap.add_argument(
        "--base", type=Path, help="합칠 기존 덮어쓰기 파일(같은 경로를 --out으로 줘도 된다)"
    )
    ap.add_argument(
        "--keep-from",
        type=Path,
        help="이 덮어쓰기 파일과 같은 값인 기존 칸은 덮지 않는다(사람 번역)",
    )
    args = ap.parse_args(argv)
    files = [q for p in args.results for q in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    cards: dict[str, dict] = {}
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            code, field, text = r["target_key"], r["target_field"], r.get("translated_text")
            if r.get("error") or not text:
                raise ValueError(
                    f"{f.name} {r['item_id']}: 번역이 없거나 오류다 ({r.get('error')})"
                )
            if field not in FIELDS:
                raise ValueError(f"{f.name} {r['item_id']}: 내보낼 수 없는 칸 {field}")
            cards.setdefault(code, {"code": code})[field] = text
    rows = [cards[c] for c in sorted(cards)]
    if args.base:
        keep = None
        if args.keep_from:
            keep = {
                (r["code"], k, v)
                for r in json.loads(args.keep_from.read_text(encoding="utf-8"))
                for k, v in r.items()
                if k != "code"
            }
        rows = merge_into(
            json.loads(args.base.read_text(encoding="utf-8")), rows, args.keep_base, keep
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(files)}개 파일, 카드 {len(rows)}장, 칸 {sum(len(r) - 1 for r in rows)}개 → {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""특성 큐레이션(`traits.json`, git 제외)에서 확정값만 뽑아 저장소에 둘 `traits_curated.json`을 만든다.

    uv run python games/ahlcg/scripts/export_public_curation.py [--src games/ahlcg/data/traits.json] [--out ...]

- 남기는 것: 언어마다 확정 목록(`[선택, 후보…, "__CURATED__"]`)과 영어 원문, `metadata`의 category·generated·ja_source·note.
- 빼는 것: 공식 번역 문자열(카드 데이터에서 다시 채워진다), 확정 안 된 후보, 공식 번역 득표(`metadata.votes`).
  확정 언어가 하나도 없는 항목은 뺀다.
- `build_card_pairs.py`는 `traits.json`이 없으면 이 파일에서 시작해 공식 번역을 다시 채운다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.card_pairs import is_curated  # noqa: E402
from src.core.games import game_data_dir  # noqa: E402

KEEP_META = ("category", "generated", "ja_source", "note")


def public_items(items: list[dict]) -> list[dict]:
    out = []
    for x in items:
        tr = {lang: v for lang, v in x["translations"].items() if is_curated(v)}
        if not tr:
            continue
        meta = {k: v for k, v in (x.get("metadata") or {}).items() if k in KEEP_META}
        out.append({**x, "translations": {"en": x["source_text"], **tr}, "metadata": meta})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, default=game_data_dir() / "traits.json")
    ap.add_argument("--out", type=Path, default=game_data_dir() / "traits_curated.json")
    args = ap.parse_args(argv)
    items = public_items(json.loads(args.src.read_text(encoding="utf-8")))
    args.out.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(items)}개")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

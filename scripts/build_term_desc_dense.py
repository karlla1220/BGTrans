"""게임 용어의 규칙 설명 Dense 벡터(Nemotron-Embed, 문서 쪽)를 만든다. 검색의 '관련 규칙' 칸이 쓴다.

    uv run python scripts/build_term_desc_dense.py --lang ko [--data-dir DIR] [--generated-dir DIR] [--out DIR] [--url URL]

- 용어: `src.store.product_glossary.load_product_glossary`의 게임 용어(확정 번역이 있는 것)
- 문서: "표제어: definition relevant_rule(앞 400자)"(영어). 규칙은 표제어보다 설명으로 찾는다
  (`experiments/term_token_level/desc_dense.py`, `experiments/translation_attribution/`).
- 출력 `--out`(기본 `$DATA/generated/term_desc_dense/<lang>/`): `ids.json`, `vectors.npy`(float16, 정규화), `manifest.json`.
  용어집이 바뀌면 다시 돌리고 `scripts/build_lancedb.py`로 적재한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.dense_encoder import DIM, embed  # noqa: E402
from src.store.product_glossary import game_terms_path, load_product_glossary  # noqa: E402

RULE_CHARS = 400


def description(item: dict) -> str:
    enr = (item.get("metadata") or {}).get("enrichment") or {}
    rule = (enr.get("relevant_rule") or "")[:RULE_CHARS]
    return f"{item['source_text']}: {enr.get('definition') or ''} {rule}".strip()


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--data-dir", type=Path, default=game_data_dir())
    ap.add_argument("--generated-dir", type=Path, default=data / "generated")
    ap.add_argument("--out", type=Path, help="기본 $DATA/generated/term_desc_dense/<lang>")
    ap.add_argument("--url", default=os.environ.get("BGTRANS_DENSE_URL", "http://localhost:8107"))
    args = ap.parse_args(argv)
    args.out = args.out or data / "generated" / "term_desc_dense" / args.lang

    items, _ = load_product_glossary(args.data_dir, args.generated_dir, args.lang)
    terms = [x for x in items if x["cls"] == "game_term"]
    docs = [description(x) for x in terms]
    if docs:
        with httpx.Client() as cl:
            vecs = np.concatenate(
                [embed(cl, args.url, docs[i : i + 32], "document") for i in range(0, len(docs), 32)]
            )
    else:  # 대상 언어로 확정된 게임 용어가 없다(새 언어)
        vecs = np.zeros((0, DIM), np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ids.json").write_text(json.dumps([x["id"] for x in terms]) + "\n")
    np.save(args.out / "vectors.npy", vecs.astype(np.float16))
    write_manifest(args.out, script="scripts/build_term_desc_dense.py", args=vars(args),
                   inputs=[game_terms_path(args.generated_dir, args.lang), args.data_dir / "game_terms_manual.json"],
                   outputs={"terms": len(terms), "doc": f"source_text: definition relevant_rule[:{RULE_CHARS}]",
                            "model": "nemotron-embed (Nemotron-3.5-Embed-8B), input_type=document"})  # fmt: skip
    print(f"완료: {args.out} ({len(terms)}개)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

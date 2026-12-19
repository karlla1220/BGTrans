"""한국어판 허브에 인용된 공식 카드 문구(정오표 개정 문구, FAQ 인용, 카드 목록)를 영어 카드 문장과 짝짓는다.

    uv run python games/ahlcg/scripts/build_card_text_pairs.py --lang ko [--hub DIR] [--arkhamdb DIR] [--out DIR] [--url URL]

조우·시나리오 카드의 공식 번역은 공개 자료에 없어서, 허브에 인용된 문구가 사실상 유일한 창구다.
- 대상 언어: `--hub`(기본 `$DATA/external/arkhamfiles.github.io`)의 `raw/errata.html`(개정 문구 칸만), `json/faq.json`
  (큰따옴표 인용), `json/encounter_cards.json`(칸 값이 대상 언어인 것)
- 영어: `--arkhamdb`(기본 `$DATA/external/arkhamdb-json-data`)의 `pack/**/*.json`(정오표가 반영된 현재 카드 문장)
- 짝짓기: `games.ahlcg.adapters.card_text_pairs`. 조각마다 후보 카드의 영어 칸과 그 문장·절 조각 중 Dense 유사도가 가장 높은
  것(정오표 `--threshold`, FAQ 인용 `--faq-threshold` 이상, 글자 수 비율 `--min-len-ratio`~`--max-len-ratio`). 카드 목록은 같은 코드·칸끼리 바로 짝짓는다.
- 출력 `--out`(기본 저장소 `games/ahlcg/data/official_tm/card_text/`, git으로 관리): `card_text_pairs.json`(TM 모양. `source_key`는 영어 칸 이름,
  `origin`은 errata/faq_quote/hub_card), `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.card_text_pairs import (  # noqa: E402
    en_candidates,
    errata_snippets,
    faq_quote_snippets,
    hub_card_pairs,
    resolve_card,
)
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.dense_encoder import embed  # noqa: E402

NS = uuid.UUID("3d9a1f6e-5b2c-4e8d-a7f1-2c6b9e0d4a83")


def encode(client: httpx.Client, url: str, texts: list[str]) -> np.ndarray:
    vecs = [embed(client, url, texts[i : i + 32], "document") for i in range(0, len(texts), 32)]
    return np.concatenate(vecs).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument(
        "--target-chars",
        default="[가-힣]",
        help="대상 언어 글자 정규식(허브가 한국어라 기본은 한글)",
    )
    ap.add_argument("--hub", type=Path, default=data / "external/arkhamfiles.github.io")
    ap.add_argument("--arkhamdb", type=Path, default=data / "external/arkhamdb-json-data")
    ap.add_argument("--out", type=Path, default=game_data_dir() / "official_tm/card_text")
    ap.add_argument("--url", default=os.environ.get("BGTRANS_DENSE_URL", "http://localhost:8107"))
    ap.add_argument("--threshold", type=float, default=0.5, help="정오표 개정 문구")
    ap.add_argument("--faq-threshold", type=float, default=0.6,
                    help="FAQ 인용. 카드 문장이 아닌 상황 설명 인용이 많아 더 높게 둔다")  # fmt: skip
    ap.add_argument("--min-len-ratio", type=float, default=0.3)
    ap.add_argument("--max-len-ratio", type=float, default=1.8)
    args = ap.parse_args(argv)

    has_target = re.compile(args.target_chars)
    pack_files = sorted((args.arkhamdb / "pack").glob("**/*.json"))
    en_cards = {c["code"]: c for p in pack_files for c in json.loads(p.read_text(encoding="utf-8"))}
    errata = errata_snippets((args.hub / "raw/errata.html").read_text(encoding="utf-8"))
    faq = faq_quote_snippets(
        json.loads((args.hub / "json/faq.json").read_text(encoding="utf-8")), has_target
    )
    hub = hub_card_pairs(
        json.loads((args.hub / "json/encounter_cards.json").read_text(encoding="utf-8")),
        en_cards,
        has_target,
    )
    snippets = [
        *({**x, "origin": "errata"} for x in errata),
        *({**x, "origin": "faq_quote"} for x in faq),
    ]
    cands = [en_candidates(en_cards, s["codes"]) for s in snippets]
    en_texts = list(dict.fromkeys(t for cs in cands for _, _, t, _ in cs))
    print(
        f"정오표 {len(errata)}, FAQ 인용 {len(faq)}, 카드 목록 {len(hub)}, 영어 후보 {len(en_texts)}",
        flush=True,
    )

    with httpx.Client() as cl:
        tgt_vec = encode(cl, args.url, [s["text"] for s in snippets])
        en_vec = encode(cl, args.url, en_texts)
    en_row = {t: i for i, t in enumerate(en_texts)}

    rows: list[dict] = []
    dropped = {"no_candidate": 0, "below_threshold": 0, "len_ratio": 0}

    def add(en: str, tgt: str, code: str, field: str, origin: str, meta: dict) -> None:
        card = resolve_card(en_cards, code) or {}
        rows.append({
            "id": str(uuid.uuid5(NS, f"{origin}:{code}:{field}:{en}:{tgt}")),
            "source_lang": "en", "source_text": en, "translations": {"en": en, args.lang: tgt},
            "metadata": {"source_key": field, "origin": origin, "code": card.get("code", code),
                         "pack_code": card.get("pack_code"), "type_code": card.get("type_code"), **meta},
        })  # fmt: skip

    for s, cs, v in zip(snippets, cands, tgt_vec, strict=True):
        if not cs:
            dropped["no_candidate"] += 1
            continue
        sims = en_vec[[en_row[t] for _, _, t, _ in cs]] @ v
        k = int(np.argmax(sims))
        code, field, _, en = cs[k]
        ratio = len(s["text"]) / max(1, len(en))
        if sims[k] < (args.faq_threshold if s["origin"] == "faq_quote" else args.threshold):
            dropped["below_threshold"] += 1
        elif not args.min_len_ratio <= ratio <= args.max_len_ratio:
            dropped["len_ratio"] += 1
        else:
            add(
                en,
                s["text"],
                code,
                field,
                s["origin"],
                {"entry": s["entry"], "score": round(float(sims[k]), 4)},
            )
    for h in hub:
        add(h["en"], h["tgt"], h["code"], h["field"], "hub_card", {})
    rows = list({r["id"]: r for r in rows}.values())

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "card_text_pairs.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    by_origin: dict[str, int] = {}
    for r in rows:
        by_origin[r["metadata"]["origin"]] = by_origin.get(r["metadata"]["origin"], 0) + 1
    outputs = {"pairs": len(rows), "by_origin": by_origin, "dropped": dropped,
               "model": "nemotron-embed (Nemotron-3.5-Embed-8B), input_type=document"}  # fmt: skip
    write_manifest(args.out, script="games/ahlcg/scripts/build_card_text_pairs.py", args=vars(args),
                   inputs=[args.hub / "raw/errata.html", args.hub / "json/faq.json",
                           args.hub / "json/encounter_cards.json", args.arkhamdb],
                   outputs=outputs)  # fmt: skip
    print(f"완료: {args.out} {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

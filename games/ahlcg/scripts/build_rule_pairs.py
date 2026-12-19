"""규칙 참조 안내서와 FAQ의 영어-대상 언어 짝을 만든다.

    uv run python games/ahlcg/scripts/build_rule_pairs.py --lang ko [--hub DIR] [--web DIR] [--out DIR] [--url URL]

- 영어: `--web`(기본 `$DATA/external/arkhamdb-web`)의 `rules.html`(arkhamdb.com/rules), `faqs/p<n>.html`(arkhamdb.com/faqs/<n>)
- 대상 언어: `--hub`(기본 `$DATA/external/arkhamfiles.github.io`, 한국어판 허브)의 `raw/rule_reference.html`, `json/faq.json`
- 짝짓기: `games.ahlcg.adapters.rule_pairs`. 뜻 유사도는 Dense 서버(`/v2/embed`, document)로 잰다.
  규칙은 같은 항목 id 안에서 순서를 지켜(유사도 `--rule-threshold` 이상), id가 한쪽에만 있는 항목의 문단은
  서로 순서 없이(`--rest-threshold` 이상), 규칙 보충 해설(허브 `raw/notes.html`)은 영어 규칙 문단 전체와
  순서 없이(`--rest-threshold` 이상, `source_key: rulings`), FAQ는 같은 카드 코드 안에서(`--faq-threshold` 이상).
- 출력 `--out`(기본 저장소 `games/ahlcg/data/official_tm/rule_pairs/`. 정렬 결과를 git으로 관리해 허브나 Dense 서버 없이도 DB를 다시 만든다): `rule_pairs.json`, `faq_pairs.json`(TM과 같은 모양:
  id, source_lang, source_text, translations, metadata), `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.rule_pairs import (  # noqa: E402
    align_monotonic,
    faq_candidates,
    faq_entries_en,
    faq_entries_tgt,
    match_best,
    rule_sections,
)
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.dense_encoder import embed  # noqa: E402

NS = uuid.UUID("6b0f3c1e-2f0a-4c7e-9a51-1d2b7c9e4a10")


def encode(client: httpx.Client, url: str, texts: list[str]) -> np.ndarray:
    vecs = [embed(client, url, texts[i : i + 32], "document") for i in range(0, len(texts), 32)]
    return np.concatenate(vecs).astype(np.float32) if vecs else np.zeros((0, 1), np.float32)


def row(kind: str, key: str, en: str, tgt: str, lang: str, meta: dict) -> dict:
    return {
        "id": str(uuid.uuid5(NS, f"{kind}:{key}:{en}:{tgt}")),
        "source_lang": "en",
        "source_text": en,
        "translations": {"en": en, lang: tgt},
        "metadata": {"source_key": kind, **meta},
    }


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--hub", type=Path, default=data / "external/arkhamfiles.github.io")
    ap.add_argument("--web", type=Path, default=data / "external/arkhamdb-web")
    ap.add_argument("--out", type=Path, default=game_data_dir() / "official_tm/rule_pairs")
    ap.add_argument("--url", default=os.environ.get("BGTRANS_DENSE_URL", "http://localhost:8107"))
    ap.add_argument("--rule-threshold", type=float, default=0.48)
    ap.add_argument("--rest-threshold", type=float, default=0.56)
    ap.add_argument(
        "--min-len-ratio",
        type=float,
        default=0.3,
        help="대상/영어 글자 수 비율 하한(ko 기준). 한쪽이 다른 쪽 일부만 옮긴 짝을 뺀다",
    )
    ap.add_argument("--max-len-ratio", type=float, default=1.8)
    ap.add_argument("--faq-threshold", type=float, default=0.5)
    args = ap.parse_args(argv)

    en_rules = rule_sections((args.web / "rules.html").read_text(encoding="utf-8"))
    tgt_rules = rule_sections((args.hub / "raw/rule_reference.html").read_text(encoding="utf-8"))
    tgt_notes = rule_sections((args.hub / "raw/notes.html").read_text(encoding="utf-8"))
    faq_pages = sorted((args.web / "faqs").glob("p*.html"), key=lambda p: int(p.stem[1:]))
    en_faq = [e for p in faq_pages for e in faq_entries_en(p.read_text(encoding="utf-8"))]
    tgt_faq = faq_entries_tgt(json.loads((args.hub / "json/faq.json").read_text(encoding="utf-8")))
    common = [s for s in tgt_rules if s in en_rules and en_rules[s] and tgt_rules[s]]
    print(
        f"규칙 항목 {len(common)}개 공통, FAQ 영어 {len(en_faq)} / 대상 {len(tgt_faq)} ({len(faq_pages)}쪽)",
        flush=True,
    )

    rules_out: list[dict] = []
    faq_out: list[dict] = []
    with httpx.Client() as cl:
        for sid in common:
            en_b, tg_b = en_rules[sid], tgt_rules[sid]
            sim = (
                encode(cl, args.url, [b.text for b in en_b])
                @ encode(cl, args.url, [b.text for b in tg_b]).T
            )
            for i, j, s in align_monotonic(sim, args.rule_threshold):
                meta = {"section": sid, "en_index": i, "tgt_index": j, "score": round(s, 4),
                        "classes": tg_b[j].classes}  # fmt: skip
                rules_out.append(
                    row("rule_reference", sid, en_b[i].text, tg_b[j].text, args.lang, meta)
                )
        # 항목 id가 바뀐 항목(부록, 이름이 바뀐 항목)은 남은 문단끼리 순서 없이 맞춘다(더 높은 기준)
        rest_en = [(sid, b) for sid, bs in en_rules.items() if sid not in common for b in bs]
        rest_tg = [(sid, b) for sid, bs in tgt_rules.items() if sid not in common for b in bs]
        sim = (
            encode(cl, args.url, [b.text for _, b in rest_en])
            @ encode(cl, args.url, [b.text for _, b in rest_tg]).T
        )
        for i, j, s in match_best(sim, args.rest_threshold):
            (en_sid, eb), (tg_sid, tb) = rest_en[i], rest_tg[j]
            meta = {
                "section": tg_sid,
                "en_section": en_sid,
                "score": round(s, 4),
                "classes": tb.classes,
            }
            rules_out.append(row("rule_reference", tg_sid, eb.text, tb.text, args.lang, meta))
        # 규칙 보충 해설(FAQ 문서의 규칙 해설 항목): ArkhamDB는 이를 규칙 페이지에 넣었으므로 영어 규칙 문단 전체와 맞춘다
        all_en = [(sid, b) for sid, bs in en_rules.items() for b in bs]
        notes = [(sid, b) for sid, bs in tgt_notes.items() for b in bs]
        sim = (
            encode(cl, args.url, [b.text for _, b in all_en])
            @ encode(cl, args.url, [b.text for _, b in notes]).T
        )
        for i, j, s in match_best(sim, args.rest_threshold):
            (en_sid, eb), (tg_sid, tb) = all_en[i], notes[j]
            meta = {
                "section": tg_sid,
                "en_section": en_sid,
                "score": round(s, 4),
                "classes": tb.classes,
            }
            rules_out.append(row("rulings", tg_sid, eb.text, tb.text, args.lang, meta))
        cands = faq_candidates(en_faq, tgt_faq)
        en_vec = encode(cl, args.url, [e["text"] for e in en_faq])
        tgt_vec = encode(cl, args.url, [t["text"] for t in tgt_faq])
    used_en: set[int] = set()
    used_tgt: set[int] = set()
    for code, (ei, tj) in sorted(cands.items()):
        ei = [i for i in ei if i not in used_en]
        tj = [j for j in tj if j not in used_tgt]
        if not ei or not tj:
            continue
        sim = en_vec[ei] @ tgt_vec[tj].T
        for a, b, s in match_best(sim, args.faq_threshold):
            i, j = ei[a], tj[b]
            used_en.add(i)
            used_tgt.add(j)
            meta = {
                "code": code,
                "faq_id": tgt_faq[j]["id"],
                "updated": en_faq[i]["updated"],
                "score": round(s, 4),
            }
            faq_out.append(
                row("faq", tgt_faq[j]["id"], en_faq[i]["text"], tgt_faq[j]["text"], args.lang, meta)
            )

    def ratio_ok(r: dict) -> bool:
        lang_text = r["translations"][args.lang]
        return (
            args.min_len_ratio
            <= len(lang_text) / max(1, len(r["source_text"]))
            <= args.max_len_ratio
        )

    n_before = len(rules_out)
    rules_out = list(
        {r["id"]: r for r in rules_out if ratio_ok(r)}.values()
    )  # 같은 항목의 같은 짝(도표 라벨 등)은 하나만
    dropped_ratio = n_before - len(rules_out)  # 길이 비율로 뺀 것과 중복을 합한 수
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("rule_pairs.json", rules_out), ("faq_pairs.json", faq_out)):
        (args.out / name).write_text(
            json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    n_tgt_blocks = sum(len(tgt_rules[s]) for s in common)
    outputs = {
        "rule_pairs": len(rules_out), "rule_dropped_len_ratio_or_dup": dropped_ratio, "rule_tgt_blocks_in_common_sections": n_tgt_blocks,
        "faq_pairs": len(faq_out), "faq_en": len(en_faq), "faq_tgt": len(tgt_faq),
        "model": "nemotron-embed (Nemotron-3.5-Embed-8B), input_type=document",
    }  # fmt: skip
    write_manifest(args.out, script="games/ahlcg/scripts/build_rule_pairs.py", args=vars(args),
                   inputs=[args.web / "rules.html", *faq_pages, args.hub / "raw/rule_reference.html", args.hub / "raw/notes.html",
                           args.hub / "json/faq.json"], outputs=outputs)  # fmt: skip
    print(f"완료: {args.out} {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

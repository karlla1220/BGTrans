"""제품 용어집의 용어 토큰 벡터(Vultron, 쿼리 경로)와 용어별 점수 보정값을 만든다.

    uv run python scripts/build_term_tokens.py --lang ko [--url URL] [--out PATH]

- 용어: `src.store.product_glossary.load_product_glossary`(확정 번역이 있는 용어만). 영어 표기를 인코딩한다.
- 보정값: 평가 문장을 뺀 제품 TM 영어 문장 1,500개(시드 0)에 대한 용어별 역방향 MaxSim 점수의
  평균(`mu`)과 표준편차(`sd`). 평가 문장은 `--eval-queries`(기본 `$DATA/raw/source/queries.json`)의 id와
  영어 원문으로 가린다.
- 출력 `--out`(기본 `$DATA/generated/term_tokens/<lang>/`): `ids.json`, `tokens.npy`(float16, 용어 순서로 이어 붙임),
  `tokens_len.npy`, `stats.json`(`mu`, `sd`, 배경 문장 id), `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.late_encoder import DIM, encode_queries  # noqa: E402
from src.retrieval.normalize import clean_text  # noqa: E402
from src.retrieval.reverse_maxsim import SD_FLOOR, raw_scores, term_tokens_from_arrays  # noqa: E402
from src.store.product_glossary import game_terms_path, load_product_glossary  # noqa: E402

BG_N = 1500
BG_SEED = 0


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--data-dir", type=Path, default=game_data_dir())
    ap.add_argument("--generated-dir", type=Path, default=data / "generated")
    ap.add_argument("--eval-queries", type=Path, default=data / "raw/source/queries.json")
    ap.add_argument("--out", type=Path, help="기본 $DATA/generated/term_tokens/<lang>")
    ap.add_argument("--url", default=os.environ.get("BGTRANS_LATE_URL", "http://localhost:8113"))
    args = ap.parse_args(argv)
    args.out = args.out or data / "generated" / "term_tokens" / args.lang

    glossary, g_info = load_product_glossary(args.data_dir, args.generated_dir, args.lang)
    tm_path = args.generated_dir / "card_pairs/translation_memory_final.json"
    tm = json.loads(tm_path.read_text(encoding="utf-8"))
    # 평가 사본(raw/)이 없으면(처음부터 만들 때) 뺄 평가 문장이 없다
    queries = json.loads(args.eval_queries.read_text(encoding="utf-8")) if args.eval_queries.exists() else []
    eval_ids = {q["id"] for q in queries}
    eval_texts = {clean_text(q["texts"]["en"]).lower() for q in queries}
    pool = [x for x in tm if x["id"] not in eval_ids
            and clean_text(x["source_text"]).lower() not in eval_texts]  # fmt: skip
    pick = np.random.default_rng(BG_SEED).choice(len(pool), BG_N, replace=False)
    bg = [pool[i] for i in sorted(pick)]
    print(
        f"용어 {len(glossary)}개 {g_info['kept_by_cls']}, 배경 문장 {len(bg)}/{len(pool)}",
        flush=True,
    )

    t0 = time.monotonic()
    if not glossary:  # 대상 언어로 확정된 용어가 없다(새 언어): 빈 벡터 파일만 쓴다
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ids.json").write_text("[]\n")
        np.save(args.out / "tokens.npy", np.zeros((0, DIM), np.float16))
        np.save(args.out / "tokens_len.npy", np.zeros(0, np.int64))
        (args.out / "stats.json").write_text(json.dumps({"mu": [], "sd": [], "bg_ids": []}) + "\n")
        write_manifest(args.out, script="scripts/build_term_tokens.py", args=vars(args), inputs=[],
                       outputs={"terms": 0, "glossary": g_info})  # fmt: skip
        print(f"용어 없음: 빈 파일 {args.out}")
        return 0
    with httpx.Client() as cl:
        terms = encode_queries(cl, args.url, [g["source_text"] for g in glossary])
        print(f"  용어 인코딩 {time.monotonic() - t0:.0f}s", flush=True)
        bg_vecs = encode_queries(cl, args.url, [x["source_text"] for x in bg])
        print(f"  배경 문장 인코딩 {time.monotonic() - t0:.0f}s", flush=True)

    lens = np.array([len(v) for v in terms], dtype=np.int64)
    flat = np.concatenate(terms)
    zeros = np.zeros(len(glossary), np.float32)
    tt = term_tokens_from_arrays([g["id"] for g in glossary], flat, lens, zeros, zeros + 1)
    sc = np.stack([raw_scores(b, tt) for b in bg_vecs])
    mu, sd = sc.mean(0), np.maximum(sc.std(0), SD_FLOOR)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ids.json").write_text(json.dumps([g["id"] for g in glossary]) + "\n")
    np.save(args.out / "tokens.npy", flat.astype(np.float16))
    np.save(args.out / "tokens_len.npy", lens)
    stats = {"mu": mu.tolist(), "sd": sd.tolist(), "bg_ids": [x["id"] for x in bg]}
    (args.out / "stats.json").write_text(json.dumps(stats) + "\n")
    write_manifest(args.out, script="scripts/build_term_tokens.py", args=vars(args),
                   inputs=[args.data_dir / "proper_nouns.json", args.data_dir / "traits.json",
                           args.data_dir / "ability_keywords.json", tm_path,
                           args.generated_dir / "card_pairs/proper_nouns_final.json",
                           game_terms_path(args.generated_dir, args.lang), args.eval_queries],
                   outputs={"terms": len(glossary), "token_rows": int(lens.sum()), "bg_sentences": len(bg),
                            "glossary": g_info, "model": "vultron (VultronRetrieverPrime-Qwen3.5-8B-v2), "
                            "/v1/queries, 패딩 10개 제외"})  # fmt: skip
    print(f"완료: {args.out} ({time.monotonic() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

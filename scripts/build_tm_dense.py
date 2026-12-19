"""제품 TM 문장 청크의 Dense 벡터(Nemotron-Embed, 문서 쪽)를 만든다.

    uv run python scripts/build_tm_dense.py [--data-dir DIR] [--generated-dir DIR] [--cache-dir PATH] [--out PATH] [--url URL]

- TM: `src.store.product_tm.load_product_tm`(카드 TM + 규칙 짝 + `games/ahlcg/data/translation_memory_manual.json`)
- 청크: `src.retrieval.normalize.tm_chunks_of`(전체 문장 + 문장·절 단위). 같은 글자의 청크는 한 번만 인코딩한다.
- 재사용: 지난 출력(`--out`의 `texts.json`·`vectors.npy`)과 `--cache-dir`(기본 `$DATA/raw/cache`, 3차 때 같은 서버·
  같은 설정으로 만든 것)의 `tm_chunks_en_texts.json`·`tm_chunks_en.npy`에 같은 글자가 있으면 그 벡터를 쓴다.
  없는 청크(추가분)만 서버에 보낸다.
- 서버: `/v2/embed`, `input_type: document`, 정규화 후 float16. v2 `run_dense_t.py`와 같다.
- 출력 `--out`(기본 `$DATA/generated/tm_dense/`): `texts.json`(청크 글자), `vectors.npy`(float16, 행 = texts 순서),
  `manifest.json`. 인코딩 중간 결과는 `--out/partial/`에 두고 다 끝나면 지운다(다시 돌리면 이어 한다).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.dense_encoder import embed  # noqa: E402
from src.retrieval.normalize import tm_chunks_of  # noqa: E402
from src.store.product_tm import load_product_tm, product_tm_paths  # noqa: E402

BATCH = 64
WORKERS = 8
SHARD = 4096


def encode(texts: list[str], url: str, partial: Path) -> np.ndarray:
    partial.mkdir(parents=True, exist_ok=True)
    shards = []
    t0 = time.monotonic()
    with httpx.Client() as cl, cf.ThreadPoolExecutor(WORKERS) as ex:
        for s, start in enumerate(range(0, len(texts), SHARD)):
            part = texts[start : start + SHARD]
            sp = partial / f"shard_{s:04d}.npy"
            if sp.exists() and np.load(sp, mmap_mode="r").shape[0] == len(part):
                shards.append(np.load(sp))
                continue
            batches = [part[i : i + BATCH] for i in range(0, len(part), BATCH)]
            v = np.concatenate(list(ex.map(lambda b: embed(cl, url, b, "document"), batches)))
            np.save(sp, v)
            shards.append(v)
            done = start + len(part)
            print(f"  {done}/{len(texts)}  {time.monotonic() - t0:.0f}s", flush=True)
    return np.concatenate(shards) if shards else np.zeros((0, 4096), np.float16)


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", type=Path, default=game_data_dir())
    ap.add_argument("--generated-dir", type=Path, default=data / "generated")
    ap.add_argument("--cache-dir", type=Path, default=data / "raw/cache")
    ap.add_argument("--out", type=Path, default=data / "generated/tm_dense")
    ap.add_argument("--url", default=os.environ.get("BGTRANS_DENSE_URL", "http://localhost:8107"))
    args = ap.parse_args(argv)

    tm, tm_info = load_product_tm(args.data_dir, args.generated_dir)
    texts = list(dict.fromkeys(c for x in tm for c in tm_chunks_of(x["source_text"])))
    caches = [(args.out / "texts.json", args.out / "vectors.npy"),
              (args.cache_dir / "tm_chunks_en_texts.json", args.cache_dir / "tm_chunks_en.npy")]  # fmt: skip
    source: dict[str, tuple[np.ndarray, int]] = {}
    for tp, vp in reversed(caches):  # 앞의 것(지난 출력)이 우선
        if not tp.exists():
            continue
        ctexts = json.loads(tp.read_text(encoding="utf-8"))
        cvecs = np.load(vp, mmap_mode="r")
        if cvecs.shape != (len(ctexts), 4096) or cvecs.dtype != np.float16:
            raise ValueError(f"캐시 모양이 이상하다: {vp} {cvecs.shape} {cvecs.dtype}")
        source.update({t: (cvecs, i) for i, t in enumerate(ctexts)})
    new = [t for t in texts if t not in source]
    print(
        f"TM {len(tm)}문장 {tm_info}, 청크 {len(texts)}개 (재사용 {len(texts) - len(new)}, 인코딩 {len(new)})",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    partial = args.out / "partial"
    new_vecs = encode(new, args.url, partial)
    new_row = {t: i for i, t in enumerate(new)}
    vecs = np.empty((len(texts), 4096), np.float16)
    for i, t in enumerate(texts):
        if t in new_row:
            vecs[i] = new_vecs[new_row[t]]
        else:
            cv, r = source[t]
            vecs[i] = cv[r]
    source.clear()
    tmp = args.out / "vectors.tmp.npy"  # 지난 출력을 읽는 중이므로 다른 이름에 쓰고 바꾼다
    np.save(tmp, vecs)
    os.replace(tmp, args.out / "vectors.npy")
    (args.out / "texts.json").write_text(
        json.dumps(texts, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shutil.rmtree(partial)
    write_manifest(args.out, script="scripts/build_tm_dense.py", args=vars(args),
                   inputs=[*product_tm_paths(args.data_dir, args.generated_dir), args.cache_dir / "tm_chunks_en_texts.json", args.cache_dir / "tm_chunks_en.npy"],
                   outputs={"tm": tm_info, "chunks": len(texts), "reused": len(texts) - len(new), "encoded": len(new),
                            "model": "nemotron-embed (Nemotron-3.5-Embed-8B), input_type=document"})  # fmt: skip
    print(f"완료: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

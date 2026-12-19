"""공용 LanceDB 적재 (공용 테이블을 쓰는 유일한 스크립트).

인자만 받는다. 파일이 없거나 깨졌으면 오류로 멈춘다. 새 인코딩, LLM 호출, 네트워크 접근은 없다.

    uv run python scripts/build_lancedb.py --lang ko [--data-dir DIR] [--curation-dir DIR] [--uri URI]

입력
- 제품 테이블(glossary, glossary_tokens, glossary_desc, tm, tm_chunks): 저장소 `data/`(큐레이션 확정값, 문형 사양)와
  `<data-dir>/generated/`(card_pairs, game_terms, term_tokens, term_desc_dense, tm_dense). 용어집은
  `src.store.product_glossary`(확정 번역이 있는 용어만), TM은 `src.store.product_tm`(카드 TM, 규칙 짝, 손으로 쓴 예문)
  중 대상 언어 번역이 있는 행만 넣는다.
- 평가 테이블(eval_queries, eval_manual20, eval_retrieval_snapshot): `<data-dir>/raw/`(3차 평가 사본, 읽기 전용). 없으면 건너뛴다.
  평가 쿼리와 id 또는 영어 원문이 같은 TM 행은 `is_eval_query`로 표시해 검색에서 뺀다.

출력은 `<data-dir>/lancedb/<lang>/`의 테이블들과 그 안의 `MANIFEST.json`이다. 설계와 열 정의는 `docs/DESIGN.md` 3절.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS, BTree, IvfHnswSq, LabelList

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import describe_input  # noqa: E402
from src.retrieval.late_encoder import DIM as TOKEN_DIM  # noqa: E402
from src.retrieval.normalize import (  # noqa: E402
    TEMPLATE_RX,
    clean_text,
    lemma_keys,
    make_variants,
    norm_tokens,
    snowball_key,
    suffix_key,
    tm_chunks_of,
)
from src.retrieval.patterns import Patterns, load_patterns, match_patterns  # noqa: E402
from src.store import open_store  # noqa: E402
from src.store.product_glossary import game_terms_path, load_product_glossary  # noqa: E402
from src.store.product_tm import load_product_tm, product_tm_paths  # noqa: E402

CLASSES = ("proper_noun", "keyword", "game_term")
DENSE_DIM = 4096  # Dense 방식 자리의 벡터 차원(측정 모델 Nemotron-Embed 8B)

SNAPSHOT_TOP_SCHEMA = pa.list_(pa.struct([("id", pa.string()), ("score", pa.float32())]))
GOLD_SCHEMA = pa.list_(
    pa.struct(
        [("id", pa.string()), ("match", pa.string()), ("span", pa.string()), ("amb", pa.bool_())]
    )
)


# ----------------------------------------------------------------------------- 입력 읽기
def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"필요한 파일이 없다: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"필요한 파일이 없다: {path}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n} JSON이 깨졌다: {e}") from e
    return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- TM 용어 매칭
TOKEN_RX = re.compile(r"[a-zA-Z0-9]+")
NO_PLURAL_WORDS = {
    "you", "your", "may", "must", "fast", "then", "when", "after",
    "instead", "hidden", "before", "unless", "cannot", "always",
}  # fmt: skip


def word_stems(w: str) -> set[str]:
    w = w.lower()
    st = {w}
    if w.endswith("ies") and len(w) > 4:
        st.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        st.add(w[:-2])
    if w.endswith("s") and len(w) > 2:
        st.add(w[:-1])
    return st


def term_to_regex(term: str, case_sensitive: bool) -> re.Pattern:
    """3차 평가 세트 `v2/build_v2.term_to_regex`와 같다. 단어 경계 정규식, 마지막 단어만 복수형 허용."""
    words = term.split()
    parts = []
    for i, w in enumerate(words):
        if i < len(words) - 1:
            parts.append(re.escape(w))
            continue
        wl = w.lower()
        if case_sensitive:
            if w[-1].isalpha() and not wl.endswith("s"):
                parts.append(re.escape(w) + r"(?:es|s)?")
            else:
                parts.append(re.escape(w))
        elif wl.endswith("ies") and len(w) > 4:
            parts.append(re.escape(w[:-3]) + r"(?:y|ies)")
        elif wl == "classes":
            parts.append(re.escape(w[:-2]) + r"(?:es)?")
        elif wl.endswith("s") and not wl.endswith("ss") and wl != "mythos" and len(w) > 3:
            parts.append(re.escape(w[:-1]) + r"s?")
        elif w[-1].isalpha() and wl not in NO_PLURAL_WORDS:
            parts.append(re.escape(w) + r"(?:es|s)?")
        else:
            parts.append(re.escape(w))
    return re.compile(rf"(?<!\w){r'\s+'.join(parts)}(?!\w)", 0 if case_sensitive else re.IGNORECASE)


class TermMatcher:
    """TM 영어 원문에 나오는 용어집 항목을 찾는다. 3차 평가 세트의 정답 정의(`v2/build_v2.TermMatcher`).

    고유명사·키워드는 대소문자를 구분하고 게임 용어는 구분하지 않는다. 가장 긴 표기부터 겹치지 않게 잡는다.
    질의 쪽 E1(대소문자 무시 표제어 사전 매칭)과 짝이 되는 TM 쪽 정의다. E1을 그대로 TM에 쓰면
    'hope', 'dreams' 같은 흔한 낱말이 고유명사로 잡힌다(측정: 고유명사 적중 14,031건 대 8,231건).
    """

    def __init__(self, glossary: list[dict]):
        by_key: dict[tuple[bool, str], list[str]] = defaultdict(list)
        for g in glossary:
            cs = g["cls"] in ("proper_noun", "keyword")
            by_key[(cs, g["source_text"] if cs else g["source_text"].lower())].append(g["id"])
        self.by_stem: dict[str, list] = defaultdict(list)
        for idx, ((cs, term), ids) in enumerate(
            sorted(by_key.items(), key=lambda kv: len(kv[0][1]), reverse=True)
        ):
            rx = term_to_regex(term, cs)
            m = TOKEN_RX.search(term)
            for st in word_stems(m.group(0) if m else ""):
                self.by_stem[st].append((idx, ids, rx))

    def match(self, text: str) -> set[str]:
        tok_stems: set[str] = set()
        for m in TOKEN_RX.finditer(text):
            tok_stems |= word_stems(m.group(0))
        seen: set[int] = set()
        cands = []
        for st in tok_stems:
            for entry in self.by_stem.get(st, ()):
                if entry[0] not in seen:
                    seen.add(entry[0])
                    cands.append(entry)
        cands.sort(key=lambda e: e[0])
        covered: list[tuple[int, int]] = []
        found: set[str] = set()
        for _, ids, rx in cands:
            hit = False
            for m in rx.finditer(text):
                a, b = m.span()
                if any(not (b <= ca or a >= cb) for ca, cb in covered):
                    continue
                covered.append((a, b))
                hit = True
            if hit:
                found.update(ids)
        return found


# ----------------------------------------------------------------------------- 값 정규화
def first_value(val) -> str | None:
    """키워드 큐레이션 때문에 값이 리스트일 수 있다. 첫 원소를 쓴다."""
    if isinstance(val, list):
        val = val[0] if val else None
    if val is None:
        return None
    if not isinstance(val, str):
        raise TypeError(f"번역 값이 문자열이 아니다: {val!r}")
    return val if val.strip() else None


def norm_translations(tr: dict | None) -> dict[str, str]:
    return {lang: v for lang, val in (tr or {}).items() if (v := first_value(val)) is not None}


def str_or_none(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


# ----------------------------------------------------------------------------- 테이블 만들기
RAW_GLOSSARY_SOURCES = (
    ("proper_noun", "proper_nouns_final.json"),
    ("keyword", "keywords_prep.json"),
    ("game_term", "game_terms_processed.json"),
)
ENRICHMENT_META_KEYS = (
    "classified_type",
    "context_keywords",
    "usage_pattern",
    "relevant_rule",
    "example_source_type",
)


def build_glossary_rows(items: list[dict], lang: str) -> list[dict]:
    """제품 용어집 항목(`load_product_glossary`)을 테이블 행으로 바꾼다. 순서는 그대로다."""
    rows: list[dict] = []
    for x in items:
        src = x["source_text"]
        meta = dict(x.get("metadata") or {})
        enr = meta.pop("enrichment", None) or {}
        meta.pop("generated", None)  # 후보 생성 기록(모델 근거)은 검색에 쓰지 않는다
        meta.pop("votes", None)
        examples = enr.get("example_sentences") or {}
        extra = list(enr.get("match_variants") or [])  # 사람이 정한 추가 매칭 표기(game_terms_overrides)
        meta_flat = {k: str_or_none(v) for k, v in meta.items()}
        for k in (*ENRICHMENT_META_KEYS, f"relevant_rule_{lang}"):
            if k in enr:
                meta_flat[k] = str_or_none(enr[k])
        rows.append(
            {
                "id": x["id"],
                "cls": x["cls"],
                "source_text": src,
                "canon": src.lower(),
                "variants": make_variants(src, extra),
                "lemma_key": lemma_keys(src, snowball_key, extra),
                "lemma_key_suffix": lemma_keys(src, suffix_key, extra),
                "is_template": bool(TEMPLATE_RX.search(src)),
                "translations": x["translations"],
                "definition": str_or_none(enr.get("definition")),
                "example_en": str_or_none(examples.get("en")),
                "example_tgt": str_or_none(examples.get(lang)),
                "metadata": meta_flat,
            }
        )
    return rows


def glossary_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("id", pa.string()),
                ("cls", pa.string()),
                ("source_text", pa.string()),
                ("variants", pa.list_(pa.string())),
                ("lemma_key", pa.list_(pa.string())),
                ("lemma_key_suffix", pa.list_(pa.string())),
                ("is_template", pa.bool_()),
                ("translations", struct_type(r["translations"] for r in rows)),
                ("definition", pa.string()),
                ("example_en", pa.string()),
                ("example_tgt", pa.string()),
                ("metadata", struct_type(r["metadata"] for r in rows)),
            ]
        ),
    )


def struct_type(dicts) -> pa.DataType:
    """문자열 값 딕셔너리들의 키 합집합으로 구조체 형식을 만든다(키는 정렬)."""
    keys = sorted({k for d in dicts for k in d})
    return pa.struct([(k, pa.string()) for k in keys])


def glossary_desc_table(desc_dir: Path, glossary: list[dict]) -> pa.Table:
    """게임 용어의 규칙 설명 Dense 벡터(`scripts/build_term_desc_dense.py`). 용어집의 게임 용어 목록과 같아야 한다."""
    ids = read_json(desc_dir / "ids.json")
    want = [g["id"] for g in glossary if g["cls"] == "game_term"]
    if ids != want:
        raise ValueError(
            "규칙 설명 벡터의 용어 목록이 용어집의 게임 용어와 다르다. scripts/build_term_desc_dense.py를 다시 돌린다"
        )
    vecs = np.load(desc_dir / "vectors.npy")
    if vecs.dtype != np.float16 or vecs.shape != (len(ids), DENSE_DIM):
        raise ValueError(f"term_desc_dense vectors.npy 모양이 이상하다: {vecs.shape} {vecs.dtype}")
    return pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vecs.ravel(), type=pa.float16()), DENSE_DIM
            ),
        }
    )


def glossary_tokens_table(term_dir: Path, glossary: list[dict]) -> pa.Table:
    """용어별 토큰 벡터와 점수 보정값(`scripts/build_term_tokens.py`). 용어 목록이 용어집과 같아야 한다.

    다르면(용어집이 바뀌었는데 토큰 벡터를 다시 만들지 않았으면) 멈춘다.
    """
    ids = read_json(term_dir / "ids.json")
    if ids != [g["id"] for g in glossary]:
        new = len({g["id"] for g in glossary} - set(ids))
        raise ValueError(
            f"용어 토큰 벡터의 용어 목록이 용어집과 다르다(없는 용어 {new}개). "
            "scripts/build_term_tokens.py를 다시 돌린다"
        )
    flat = np.load(term_dir / "tokens.npy")
    lens = np.load(term_dir / "tokens_len.npy")
    if (
        flat.dtype != np.float16
        or flat.shape != (int(lens.sum()), TOKEN_DIM)
        or len(lens) != len(ids)
    ):
        raise ValueError(f"tokens.npy 모양이 이상하다: {flat.shape} {flat.dtype} {len(lens)}")
    stats = read_json(term_dir / "stats.json")
    if len(stats["mu"]) != len(ids) or len(stats["sd"]) != len(ids):
        raise ValueError("stats.json 길이가 용어 수와 다르다")
    inner = pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel(), type=pa.float16()), TOKEN_DIM)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    return pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "tokens": pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), inner),
            "score_mu": pa.array(stats["mu"], type=pa.float32()),
            "score_sd": pa.array(stats["sd"], type=pa.float32()),
        }
    )


def build_tm_rows(
    tm_items: list[dict],
    lang: str,
    matcher: TermMatcher,
    glossary: list[dict],
    patterns: Patterns,
    eval_ids: set[str],
    eval_texts: set[str],
) -> tuple[list[dict], dict]:
    """대상 언어 번역이 있는 TM 행만 만든다. 평가 쿼리와 id나 영어 원문이 같은 행은 `is_eval_query`."""
    ids = [x["id"] for x in tm_items]
    if len(set(ids)) != len(ids):
        raise ValueError("TM ID가 중복됐다")
    cls_of = {g["id"]: g["cls"] for g in glossary}
    rows = []
    no_target = 0
    for x in tm_items:
        tr = norm_translations(x.get("translations"))
        if lang not in tr:
            no_target += 1
            continue
        md = x.get("metadata") or {}
        en_clean = clean_text(x["source_text"])
        found = matcher.match(en_clean)
        rows.append(
            {
                "id": x["id"],
                "source_text": x["source_text"],
                "source_lemma": " ".join(snowball_key(norm_tokens(en_clean))),
                "target": tr.get(lang),
                "translations": tr,
                "pn_ids": sorted(i for i in found if cls_of[i] == "proper_noun"),
                "kw_ids": sorted(i for i in found if cls_of[i] == "keyword"),
                "gt_ids": sorted(i for i in found if cls_of[i] == "game_term"),
                "pattern_ids": match_patterns(x["source_text"], patterns),
                "source_key": md.get("source_key"),
                "code": md.get("code"),
                "pack_code": md.get("pack_code"),
                "type_code": md.get("type_code"),
                "line_index": md.get("line_index"),
                "length_core_words": md.get("length_core_words"),
                "is_eval_query": x["id"] in eval_ids or eval_key(x["source_text"]) in eval_texts,
            }
        )
    n_eval = sum(r["is_eval_query"] for r in rows)
    info = {
        "generated_rows": len(tm_items),
        "no_target_translation": no_target,
        "rows": len(rows),
        "is_eval_query_rows": n_eval,
        "is_eval_query_definition": "평가 쿼리(raw/source/queries.json)와 id가 같거나, 태그를 걷고 "
        "소문자로 바꾼 영어 원문이 같은 행",
        "with_pattern": sum(bool(r["pattern_ids"]) for r in rows),
    }
    return rows, info


def tm_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("id", pa.string()),
                ("source_text", pa.string()),
                ("source_lemma", pa.string()),
                ("target", pa.string()),
                ("translations", struct_type(r["translations"] for r in rows)),
                ("pn_ids", pa.list_(pa.string())),
                ("kw_ids", pa.list_(pa.string())),
                ("gt_ids", pa.list_(pa.string())),
                ("pattern_ids", pa.list_(pa.string())),
                ("source_key", pa.string()),
                ("code", pa.string()),
                ("pack_code", pa.string()),
                ("type_code", pa.string()),
                ("line_index", pa.int32()),
                ("length_core_words", pa.int32()),
                ("is_eval_query", pa.bool_()),
            ]
        ),
    )


def tm_chunk_batches(
    dense_dir: Path, tm_rows: list[dict], batch_rows: int = 4096
) -> tuple[pa.Schema, Iterator[pa.RecordBatch], dict]:
    """검색 대상 TM 행(평가 쿼리 행 제외)의 영어 청크와 Dense 벡터(`scripts/build_tm_dense.py`)."""
    texts = read_json(dense_dir / "texts.json")
    vecs = np.load(dense_dir / "vectors.npy", mmap_mode="r")
    if vecs.dtype != np.float16 or vecs.shape != (len(texts), DENSE_DIM):
        raise ValueError(f"tm_dense vectors.npy 모양이 이상하다: {vecs.shape} {vecs.dtype}")
    row_of = {t: i for i, t in enumerate(texts)}
    docs = [(r["id"], tm_chunks_of(r["source_text"])) for r in tm_rows if not r["is_eval_query"]]
    missing = {c for _, cs in docs for c in cs if c not in row_of}
    if missing:
        raise ValueError(
            f"Dense 벡터가 없는 청크 {len(missing)}개. scripts/build_tm_dense.py를 다시 돌린다"
        )
    schema = pa.schema(
        [
            ("tm_id", pa.string()),
            ("chunk_idx", pa.int32()),
            ("chunk_text", pa.string()),
            ("vector", pa.list_(pa.float16(), DENSE_DIM)),
        ]
    )
    n_rows = sum(len(cs) for _, cs in docs)

    def gen() -> Iterator[pa.RecordBatch]:
        tm_id, chunk_idx, chunk_text, rows = [], [], [], []
        for did, cs in docs:
            for k, c in enumerate(cs):
                tm_id.append(did)
                chunk_idx.append(k)
                chunk_text.append(c)
                rows.append(row_of[c])
                if len(rows) == batch_rows:
                    yield make_batch(tm_id, chunk_idx, chunk_text, rows)
                    tm_id, chunk_idx, chunk_text, rows = [], [], [], []
        if rows:
            yield make_batch(tm_id, chunk_idx, chunk_text, rows)

    def make_batch(tm_id, chunk_idx, chunk_text, rows) -> pa.RecordBatch:
        v = np.ascontiguousarray(vecs[np.asarray(rows)])
        vec = pa.FixedSizeListArray.from_arrays(pa.array(v.ravel(), type=pa.float16()), DENSE_DIM)
        return pa.RecordBatch.from_arrays(
            [
                pa.array(tm_id, type=pa.string()),
                pa.array(chunk_idx, type=pa.int32()),
                pa.array(chunk_text, type=pa.string()),
                vec,
            ],
            schema=schema,
        )

    return schema, gen(), {"rows": n_rows, "docs": len(docs)}


def eval_key(text: str) -> str:
    return clean_text(text).lower()


def raw_cls_of(raw_dir: Path) -> dict[str, str]:
    """3차 평가 용어집(raw)의 id → 클래스. 평가 스냅숏(C0)을 클래스별로 나눌 때만 쓴다."""
    out: dict[str, str] = {}
    for cls, fn in RAW_GLOSSARY_SOURCES:
        for x in read_json(raw_dir / "source" / fn):
            out[x["id"]] = cls
    return out


def eval_queries_table(raw_dir: Path) -> pa.Table:
    queries = read_json(raw_dir / "source" / "queries.json")
    gold = {r["qid"]: r for r in read_jsonl(raw_dir / "labels" / "gold_en.jsonl")}
    strict = {r["qid"]: r for r in read_jsonl(raw_dir / "labels" / "gold_en_strict.jsonl")}
    rows = []
    for q in queries:
        if q["id"] not in gold or q["id"] not in strict:
            raise KeyError(f"라벨이 없는 쿼리: {q['id']}")
        for label in (gold[q["id"]], strict[q["id"]]):
            if label["split"] != q["split"]:
                raise ValueError(f"split이 라벨과 쿼리에서 다르다: {q['id']}")
        rows.append(
            {
                "qid": q["id"],
                "split": q["split"],
                "text_en": q["texts"]["en"],
                "text_ko": q["texts"].get("ko"),
                "gold": gold[q["id"]]["gold"],
                "gold_strict": strict[q["id"]]["gold"],
            }
        )
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("qid", pa.string()),
                ("split", pa.string()),
                ("text_en", pa.string()),
                ("text_ko", pa.string()),
                ("gold", GOLD_SCHEMA),
                ("gold_strict", GOLD_SCHEMA),
            ]
        ),
    )


def manual20_table(path: Path) -> pa.Table:
    rows = read_jsonl(path)
    for r in rows:
        missing = {"qid", "text", "text_type", "required_ids", "note"} - r.keys()
        if missing:
            raise ValueError(f"manual20.jsonl에 빠진 필드 {sorted(missing)}: {r}")
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("qid", pa.string()),
                ("text", pa.string()),
                ("text_type", pa.string()),
                ("required_ids", pa.list_(pa.string())),
                ("note", pa.string()),
            ]
        ),
    )


def snapshot_table(raw_dir: Path, cls_of: dict[str, str]) -> tuple[pa.Table, dict]:
    rows: list[dict] = []
    qids = {q["id"] for q in read_json(raw_dir / "source" / "queries.json")}

    def add(config: str, qid: str, cls: str, top) -> None:
        if qid not in qids:
            raise KeyError(f"{config}: 알 수 없는 qid {qid}")
        rows.append(
            {
                "qid": qid,
                "config": config,
                "cls": cls,
                "top": [{"id": d, "score": float(s)} for d, s in top],
            }
        )

    for path in sorted((raw_dir / "runs_g").glob("*.jsonl")):  # 3차 구성 E0~E6c (클래스당 30개)
        for r in read_jsonl(path):
            add(path.stem, r["qid"], r["cls"], r["top"])
    for path in sorted((raw_dir / "runs_t").glob("*.jsonl")):  # 3차 TM 순위 T0-*
        for r in read_jsonl(path):
            add(path.stem, r["qid"], "tm", r["top"])
    for fn, cfg_in, cfg_out in (
        ("E5_c100_fix.jsonl", "E5-mean", "E5@100"),  # 고친 벡터, 보정 없음
        ("E5z_c100_bg1500.jsonl", "E5-mean-z", "E5z@100"),  # 용어별 점수 보정(TM 1,500문장)
        ("e4_c100_cached_clauses.jsonl", "E4@100", "E4@100"),  # 캐시된 질의 절 벡터로 다시 계산
    ):
        for r in read_jsonl(raw_dir / "diag" / fn):
            if r["cfg"] == cfg_in:
                add(cfg_out, r["qid"], r["cls"], r["top"])
    c0 = [r for r in read_jsonl(raw_dir / "runs_c0" / "G0b.jsonl") if r.get("lang", "en") == "en"]
    for r in c0:  # 현행 구조 실행 결과(2차 G0b). 용어집 한 목록을 클래스별로 나눈다.
        for cls in CLASSES:
            add("C0", r["qid"], cls, [(d, s) for d, s in r["top"] if cls_of[d] == cls])
    counts = Counter(r["config"] for r in rows)
    schema = pa.schema(
        [
            ("qid", pa.string()),
            ("config", pa.string()),
            ("cls", pa.string()),
            ("top", SNAPSHOT_TOP_SCHEMA),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema), dict(sorted(counts.items()))


# ----------------------------------------------------------------------------- 적재
MIN_VECTOR_INDEX_ROWS = 5000
def create_table(db, name: str, data, **kw):
    return db.create_table(name, data=data, mode="overwrite", **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default_dir = str(local_data_dir())
    ap.add_argument(
        "--data-dir", default=default_dir, help="게임별 데이터 디렉터리(기본 $BGTRANS_DATA_DIR/<게임>)"
    )
    ap.add_argument(
        "--curation-dir",
        default=str(game_data_dir()),
        help="게임 팩 data/(큐레이션 확정값, 문형 사양)",
    )
    ap.add_argument("--lang", default="ko", help="대상 언어(용어 확정 여부와 TM 번역 기준)")
    ap.add_argument("--uri", default=None, help="LanceDB 경로(기본 <data-dir>/lancedb/<lang>)")
    ap.add_argument(
        "--manifest", default=None, help="MANIFEST.json 경로(기본 <uri>/MANIFEST.json)"
    )
    ap.add_argument("--skip-hash", action="store_true", help="원본 해시 계산 건너뛰기(테스트용)")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir).expanduser().resolve()
    curation_dir = Path(args.curation_dir).expanduser().resolve()
    gen_dir = data_dir / "generated"
    raw_dir = data_dir / "raw"
    has_raw = raw_dir.is_dir()  # 평가 사본. 없으면(처음부터 만들 때) 평가 테이블을 건너뛴다
    uri = Path(args.uri).expanduser().resolve() if args.uri else data_dir / "lancedb" / args.lang
    manifest_path = Path(args.manifest) if args.manifest else uri / "MANIFEST.json"
    db = open_store(str(uri), create=True)

    stats = read_json(raw_dir / "source" / "stats.json") if has_raw else None
    items, g_info = load_product_glossary(curation_dir, gen_dir, args.lang)
    glossary = build_glossary_rows(items, args.lang)
    matcher = TermMatcher(glossary)
    queries = read_json(raw_dir / "source" / "queries.json") if has_raw else []
    tm_items, tm_sources = load_product_tm(curation_dir, gen_dir)
    patterns_path = curation_dir / "statement_patterns.json"

    tables: dict[str, lancedb.table.Table] = {}
    skipped: dict[str, str] = {}
    extra: dict[str, dict] = {"glossary": g_info}

    print("glossary", len(glossary), flush=True)
    tables["glossary"] = create_table(db, "glossary", glossary_table(glossary))
    print("glossary_tokens", flush=True)
    tables["glossary_tokens"] = create_table(
        db, "glossary_tokens", glossary_tokens_table(gen_dir / "term_tokens" / args.lang, glossary)
    )

    print("glossary_desc", flush=True)
    tables["glossary_desc"] = create_table(
        db, "glossary_desc", glossary_desc_table(gen_dir / "term_desc_dense" / args.lang, glossary)
    )

    tm_rows, tm_info = build_tm_rows(
        tm_items, args.lang, matcher, glossary, load_patterns(patterns_path),
        {q["id"] for q in queries}, {eval_key(q["texts"]["en"]) for q in queries},
    )  # fmt: skip
    extra["tm"] = {**tm_info, "sources": tm_sources}
    print("tm", tm_info, flush=True)
    tables["tm"] = create_table(db, "tm", tm_table(tm_rows))

    schema, batches, chunk_info = tm_chunk_batches(gen_dir / "tm_dense", tm_rows)
    extra["tm_chunks"] = chunk_info
    print("tm_chunks", chunk_info, flush=True)
    tables["tm_chunks"] = create_table(
        db, "tm_chunks", pa.RecordBatchReader.from_batches(schema, batches)
    )

    if has_raw:
        eq = eval_queries_table(raw_dir)
        gold_ids = {g["id"] for gs in eq.column("gold").to_pylist() for g in gs}
        in_glossary = {g["id"] for g in glossary}
        extra["eval_queries"] = {
            "gold_ids": len(gold_ids),
            "gold_ids_not_in_glossary": len(gold_ids - in_glossary),
            "note": "라벨은 3차 용어집 id다. 제품 용어집에 없는 정답(미확정 번역 등)은 검색될 수 없다",
        }
        tables["eval_queries"] = create_table(db, "eval_queries", eq)
        if tables["eval_queries"].count_rows() != stats["queries_total"]:
            raise ValueError("eval_queries 행 수가 stats.json과 다르다")
    else:
        skipped["eval_queries"] = skipped["eval_retrieval_snapshot"] = f"평가 사본이 없다: {raw_dir}"
        print("skip eval tables:", skipped["eval_queries"], flush=True)

    manual = data_dir / "eval" / "manual20.jsonl"
    if manual.is_file():
        tables["eval_manual20"] = create_table(db, "eval_manual20", manual20_table(manual))
    else:
        skipped["eval_manual20"] = (
            f"{manual} 파일이 아직 없다(사용자가 나중에 준다). 파일이 오면 이 스크립트를 다시 돌린다"
        )
        print("skip eval_manual20:", skipped["eval_manual20"], flush=True)

    if has_raw:
        snap, snap_counts = snapshot_table(raw_dir, raw_cls_of(raw_dir))
        extra["eval_retrieval_snapshot"] = {"rows_by_config": snap_counts}
        tables["eval_retrieval_snapshot"] = create_table(db, "eval_retrieval_snapshot", snap)

    # 색인: 배열 필터(LABEL_LIST), 아이디 조회(BTREE), 전문 검색(FTS), TM 청크 벡터(IVF_HNSW_SQ, 코사인).
    # 벡터 색인은 정확 검색 대비 상위 20 겹침 0.971, 검색 130ms → 4ms(2026-11-30, 평가 쿼리 60개).
    print("indexes", flush=True)
    for col in ("pn_ids", "kw_ids", "gt_ids", "pattern_ids"):
        tables["tm"].create_index(col, config=LabelList(), replace=True)
    tables["tm"].create_index("id", config=BTree(), replace=True)
    tables["tm"].create_index(
        "source_lemma",
        config=FTS(with_position=True, stem=False, remove_stop_words=False),
        replace=True,
    )
    tables["tm_chunks"].create_index("tm_id", config=BTree(), replace=True)
    # 벡터 색인은 행이 충분할 때만(대상 언어 TM이 적은 언어는 정확 검색으로 충분하고, 색인 학습이 실패한다)
    if tables["tm_chunks"].count_rows() >= MIN_VECTOR_INDEX_ROWS:
        tables["tm_chunks"].create_index(
            "vector", config=IvfHnswSq(distance_type="cosine"), replace=True
        )
    tables["glossary"].create_index("id", config=BTree(), replace=True)
    tables["glossary"].create_index("lemma_key", config=LabelList(), replace=True)
    tables["glossary"].create_index("lemma_key_suffix", config=LabelList(), replace=True)
    if "eval_queries" in tables:
        tables["eval_queries"].create_index("qid", config=BTree(), replace=True)

    raw_hashes = {}
    if not args.skip_hash and has_raw:
        for p in sorted(raw_dir.rglob("*")):
            if p.is_file():
                raw_hashes[str(p.relative_to(raw_dir))] = {
                    "sha256": sha256(p),
                    "bytes": p.stat().st_size,
                }

    manifest = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "lancedb_version": lancedb.__version__,
        "data_dir": str(data_dir),
        "lancedb_uri": str(uri),
        "tables": {
            name: {"rows": t.count_rows(), "version": t.version, **extra.get(name, {})}
            for name, t in tables.items()
        },
        "skipped_tables": skipped,
        "inputs": {
            "lang": args.lang,
            "curation_dir": str(curation_dir),
            "files": [
                describe_input(p)
                for p in (
                    curation_dir / "proper_nouns.json",
                    curation_dir / "traits.json",
                    curation_dir / "ability_keywords.json",
                    patterns_path,
                    *product_tm_paths(curation_dir, gen_dir),
                    gen_dir / "card_pairs" / "proper_nouns_final.json",
                    game_terms_path(gen_dir, args.lang),
                    gen_dir / "term_tokens" / args.lang / "manifest.json",
                    gen_dir / "tm_dense" / "manifest.json",
                    gen_dir / "term_desc_dense" / args.lang / "manifest.json",
                )
            ],
        },
        "models": {
            "dense": {
                "slot": "Dense 방식(TM 후보 채널)",
                "measured_with": "Nemotron-Embed 8B (BGTRANS_DENSE_URL, /v2/embed input_type=document)",
                "dim": DENSE_DIM,
                "dtype": "float16, 정규화됨",
                "used_in": "tm_chunks.vector(영어 청크만, generated/tm_dense)",
            },
            "cross_encoder_family": {
                "slot": "Cross-encoder 계열(E5z, 역방향 MaxSim)",
                "measured_with": "VultronRetrieverPrime-Qwen3.5-8B-v2 (BGTRANS_LATE_URL, /v1/queries)",
                "dim": TOKEN_DIM,
                "dtype": "float16, 쿼리 경로 출력에서 끝의 패딩 10개를 뗀 본문",
                "used_in": "glossary_tokens.tokens(영어 표기, generated/term_tokens)",
                "score_stats": "score_mu/score_sd = 평가 문장을 뺀 제품 TM 영어 문장 1,500개(시드 0)에 대한 "
                "용어별 점수의 평균·표준편차(scripts/build_term_tokens.py)",
            },
        },
        "lemmatization": {
            "lemma_key": "Snowball(Porter2) 어간, 변형마다 한 키, 템플릿은 빈 목록",
            "lemma_key_suffix": "3차 접미사 규칙(ing/ed/es/s), 변형마다 한 키, 템플릿은 빈 목록",
            "tm_ids": "tm.pn_ids/kw_ids/gt_ids = 3차 평가 세트와 같은 TermMatcher(경계 정규식, 고유명사·키워드는 대소문자 구분)를 TM 영어 원문에 적용. 질의 쪽 E1·E3는 S2에서 구현한다",
            "pattern_ids": "tm.pattern_ids = games/ahlcg/data/statement_patterns.json의 정규식이 걸린 문형 id(src/retrieval/patterns.py)",
        },
        "snapshot_notes": {
            "E4@100": "3차 E4의 질의 단위(units_of)는 캐시에 없어(전체 단위 중 42%만 있음) 새 인코딩 없이 쓸 수 있는 "
            "캐시 질의 절 벡터(v2 queries_clauses: 전체 문장 + 문장·절 단위)로 최대 코사인을 다시 계산했다. "
            "용어 쪽은 3차 캐시 glossary_src_en_v3.npy. 3차 E4와 상위 30개 겹침 평균은 raw/cache/checks.json에 있다.",
            "E5@100": "고친 영어 표기 벡터(3차 진단 E5_c100_fix.jsonl의 E5-mean)",
            "E5z@100": "용어별 점수 보정(E5z_c100_bg1500.jsonl)",
            "C0": "2차 G0b 현행 구조 실행 결과 중 영어 600개, 용어집 한 목록을 클래스별로 나눔(자르지 않음)",
            "E0..E6c": "3차 runs/g 저장분 그대로(클래스당 30개). E5·E6a·E6b·E6c 일부는 버그 있는 벡터 기준이다",
            "T0-*": "3차 runs/t 저장분(cls='tm'), TM 순위",
        },
        "spark_cache_checks": read_json(raw_dir / "cache" / "checks.json") if has_raw else None,
        "raw_files": raw_hashes,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("MANIFEST", manifest_path)
    for name, info in manifest["tables"].items():
        print(f"  {name}: rows={info['rows']} version={info['version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

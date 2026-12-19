"""공용 LanceDB 열기와 적재 스크립트의 스모크 테스트.

작은 가짜 raw 디렉터리로 `scripts/build_lancedb.py`를 끝까지 돌린다(평가 사본 없이).
실제 공용 DB를 보는 테스트는 `integration` 표시가 붙어 있고 DB가 없으면 건너뛴다.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.config.settings import clear_settings_cache, get_settings, init_settings_with_defaults
from src.core.games import game_data_dir
from src.store import default_store_uri, open_store
from src.store.product_glossary import load_product_glossary

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "build_lancedb", ROOT / "scripts" / "build_lancedb.py"
)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)

DENSE, TOKEN = build.DENSE_DIM, build.TOKEN_DIM
PN1, PN2, PN3, PN_UNCONFIRMED = "pn-1", "pn-2", "pn-cur", "pn-unconfirmed"
KW1, GT1, GT2 = "kw-1", "gt-1", "gt-tmpl"
Q1, Q2, T1, T2, T3, T4, T5 = "q-1", "q-2", "tm-1", "tm-2", "tm-3", "tm-dup", "tm-if"
Q1_EN = "Calvin Wright and the Ghoul Priest wait for you to Draw 2 cards."
Q2_EN = "Hunter. Deal 3 damage to Calvin Wright."
R1 = "rule-1"
MANUAL_EN = "<b>Objective</b> - Investigators in the hallway may spend the requisite number of clues to advance."


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )


def make_inputs(data_dir: Path) -> Path:
    """가짜 입력: 제품(`generated/`, 큐레이션 디렉터리)과 평가(`raw/`). 반환은 큐레이션 디렉터리.

    용어집(확정 6개): 고유명사 3(공식 2, 큐레이션 확정 1), 키워드 1, 게임 용어 2.
    빠지는 것: 확정 전 후보 리스트인 고유명사 1개, 2자 이하 1개.
    TM 7행: 한국어 번역이 없는 1행은 빠지고, 평가 쿼리 2행과 쿼리 원문 중복 1행은 `is_eval_query`.
    """
    raw, gen, cur = data_dir / "raw", data_dir / "generated", data_dir / "curation"
    meta_pn = {
        "category": "card_name",
        "source_key": "name",
        "code": "01001",
        "type_code": "investigator",
        "pack_code": "core",
    }
    pn = [
        {"id": PN1, "source_lang": "en", "source_text": "Calvin Wright", "metadata": meta_pn,
         "translations": {"en": "Calvin Wright", "ko": "캘빈 라이트"}},
        {"id": PN2, "source_lang": "en", "source_text": "Ghoul Priest", "metadata": meta_pn,
         "translations": {"en": "Ghoul Priest", "ko": "구울 사제"}},
        {"id": PN3, "source_lang": "en", "source_text": "Lodge Guard", "metadata": meta_pn,
         "translations": {"en": "Lodge Guard"}},
        {"id": PN_UNCONFIRMED, "source_lang": "en", "source_text": "Silver Twilight", "metadata": meta_pn,
         "translations": {"en": "Silver Twilight", "ko": ["은빛 황혼", "은황혼"]}},
        {"id": "pn-dropped", "source_lang": "en", "source_text": "ch", "metadata": {},
         "translations": {"en": "ch", "ko": "치"}},
    ]  # fmt: skip
    curation = [
        {**pn[2], "translations": {"en": "Lodge Guard", "ko": ["로지 경비", "__CURATED__"]}}
    ]
    kw = [{"id": KW1, "source_lang": "en", "source_text": "Hunter", "metadata": {"category": "trait"},
           "translations": {"en": "Hunter", "ko": ["사냥꾼", "__CURATED__"]}}]  # fmt: skip
    enrich = {"classified_type": "simple", "definition": "Take cards.", "relevant_rule": None,
              "example_sentences": {"en": "Draw 1 card.", "ko": "카드 1장을 뽑습니다."}}  # fmt: skip
    gt = [
        {"id": GT1, "source_lang": "en", "source_text": "Draw", "translations": {"en": "Draw", "ko": "뽑기"},
         "metadata": {"category": "manual", "enrichment": enrich}},
        {"id": GT2, "source_lang": "en", "source_text": "Deal X damage",
         "translations": {"en": "Deal X damage", "ko": "피해 X를 줌"}, "metadata": {}},
    ]  # fmt: skip
    write_json(gen / "card_pairs" / "proper_nouns_final.json", pn)
    write_json(gen / "game_terms" / "ko" / "game_terms_processed.json", gt)
    write_json(cur / "proper_nouns.json", curation)
    write_json(cur / "traits.json", kw)
    write_json(cur / "ability_keywords.json", [])
    for fn in ("non_translatables_terms.json", "keyword_forms.json", "statement_patterns.json"):
        (cur / fn).write_text((game_data_dir() / fn).read_text(encoding="utf-8"), encoding="utf-8")

    queries = [
        {"id": Q1, "split": "dev", "texts": {"en": Q1_EN, "ko": "캘빈 라이트와 구울 사제가 기다린다."}},
        {"id": Q2, "split": "test", "texts": {"en": Q2_EN}},
    ]  # fmt: skip

    def tm_row(i, en, ko=None, **md):
        tr = {"en": en, **({"ko": ko} if ko else {})}
        meta = {"source_key": "arkhamcards_tm", "code": "01001", "pack_code": "core",
                "type_code": "arkhamcards", "side": "front", "line_index": 0,
                "length_core_words": 4, **md}  # fmt: skip
        return {
            "id": i,
            "source_lang": "en",
            "source_text": en,
            "translations": tr,
            "metadata": meta,
        }

    tm = [
        tm_row(Q1, Q1_EN, "쿼리 1"), tm_row(Q2, Q2_EN, "쿼리 2"),
        tm_row(T1, "Calvin Wright draws a card. Then he rests.", "캘빈 라이트가 카드를 뽑는다."),
        tm_row(T2, "The <b>Ghoul Priest</b> is Hunter; deal 2 damage.", "구울 사제는 사냥꾼."),
        tm_row(T3, "Nothing to see here."),  # 한국어 번역 없음 -> 빠진다
        tm_row(T4, Q2_EN.lower(), "쿼리 2 소문자"),  # 쿼리 원문과 같은 글(소문자만 다름)
        tm_row(T5, "If you succeed, deal 1 damage to the Lodge Guard.", "성공하면, 로지 경비에게 피해 1을 줍니다."),
    ]  # fmt: skip
    write_json(gen / "card_pairs" / "translation_memory_final.json", tm)
    rule = tm_row(R1, "The act deck advances if the investigators spend the requisite number of clues.",
                  "조사자들이 필요한 만큼 단서를 모아서 소비합니다.", source_key="rule_reference", code=None)  # fmt: skip
    write_json(cur / "official_tm" / "rule_pairs" / "rule_pairs.json", [rule])
    write_json(cur / "official_tm" / "card_text" / "card_text_pairs.json", [])
    write_json(cur / "tm_term_fixes.json", {"ko": []})
    write_json(cur / "translation_memory_manual.json", [
        {"en": MANUAL_EN, "ko": "<b>목표</b> - 복도에 있는 조사자들이 단서를 소비하여 진행할 수 있습니다.",
         "type_code": "act", "pack_code": "manual", "source_key": "text"},
    ])  # fmt: skip
    tm = [*tm, rule, {"source_text": MANUAL_EN}]  # 아래 Dense 청크 목록에 넣는다

    # 생성 벡터: 용어 토큰(용어마다 1~3개)과 TM 청크 Dense 벡터
    rng = np.random.default_rng(0)
    glossary, _ = load_product_glossary(cur, gen, "ko")
    lens = np.array([2, 3, 1, 1, 1, 3][: len(glossary)], dtype=np.int64)
    term_dir = gen / "term_tokens" / "ko"
    write_json(term_dir / "ids.json", [g["id"] for g in glossary])
    np.save(term_dir / "tokens.npy", rng.random((int(lens.sum()), TOKEN)).astype(np.float16))
    np.save(term_dir / "tokens_len.npy", lens)
    write_json(
        term_dir / "stats.json",
        {"mu": [0.1] * len(glossary), "sd": [0.05] * len(glossary), "bg_ids": []},
    )
    desc_dir = gen / "term_desc_dense" / "ko"
    gt_ids = [g["id"] for g in glossary if g["cls"] == "game_term"]
    write_json(desc_dir / "ids.json", gt_ids)
    write_json(desc_dir / "manifest.json", {"fixture": True})
    dv = rng.random((len(gt_ids), DENSE)).astype(np.float32)
    np.save(desc_dir / "vectors.npy", (dv / np.linalg.norm(dv, axis=1, keepdims=True)).astype(np.float16))
    chunks = list(dict.fromkeys(c for x in tm for c in build.tm_chunks_of(x["source_text"])))
    write_json(gen / "tm_dense" / "texts.json", chunks)
    for d in (term_dir, gen / "tm_dense"):
        write_json(d / "manifest.json", {"fixture": True})
    v = rng.random((len(chunks), DENSE)).astype(np.float32)
    np.save(
        gen / "tm_dense" / "vectors.npy",
        (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16),
    )

    # 평가 사본(raw): 3차 용어집(C0 클래스 나누기), 쿼리, 라벨, 실행 결과
    src = raw / "source"
    write_json(src / "proper_nouns_final.json", pn[:2])
    write_json(src / "keywords_prep.json", kw)
    write_json(src / "game_terms_processed.json", gt)
    write_json(src / "queries.json", queries)
    write_json(src / "stats.json", {"queries_total": 2})
    gold = [
        {"qid": Q1, "split": "dev", "gold": [{"id": PN1, "match": "exact", "span": "Calvin Wright", "amb": False}]},
        {"qid": Q2, "split": "test", "gold": [{"id": KW1, "match": "exact", "span": "Hunter", "amb": False},
                                               {"id": "old-term", "match": "exact", "span": "x", "amb": False}]},
    ]  # fmt: skip
    write_jsonl(raw / "labels" / "gold_en.jsonl", gold)
    write_jsonl(raw / "labels" / "gold_en_strict.jsonl", gold)
    top = [[PN1, 1.0], [GT1, 0.5]]
    write_jsonl(
        raw / "runs_g" / "E1.jsonl",
        [{"qid": q, "cls": c, "top": top[:1]} for q in (Q1, Q2) for c in build.CLASSES],
    )
    write_jsonl(
        raw / "runs_t" / "T0-gold.jsonl", [{"qid": Q1, "top": [[T1, 1.5]]}, {"qid": Q2, "top": []}]
    )
    write_jsonl(
        raw / "runs_c0" / "G0b.jsonl", [{"qid": q, "lang": "en", "top": top} for q in (Q1, Q2)]
    )
    for fn, cfg in (("E5_c100_fix.jsonl", "E5-mean"), ("E5z_c100_bg1500.jsonl", "E5-mean-z"),
                    ("e4_c100_cached_clauses.jsonl", "E4@100")):  # fmt: skip
        write_jsonl(
            raw / "diag" / fn,
            [{"cfg": cfg, "qid": q, "cls": "proper_noun", "top": top[:1]} for q in (Q1, Q2)],
        )
    write_json(raw / "cache" / "checks.json", {"fixture": True})
    return cur


def build_args(data_dir: Path, cur: Path, *more: str) -> list[str]:
    return ["--data-dir", str(data_dir), "--curation-dir", str(cur), *more]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("bgtrans_data")
    cur = make_inputs(data_dir)
    assert build.main(build_args(data_dir, cur)) == 0
    return data_dir


def test_open_store_fails_loudly_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_store(str(tmp_path / "nope"))
    db = open_store(str(tmp_path / "made"), create=True)
    assert (tmp_path / "made").is_dir() and not list(db.list_tables().tables)


def test_default_uri_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("BGTRANS_LANCEDB_URI", raising=False)
    monkeypatch.setenv("BGTRANS_DATA_DIR", str(tmp_path))
    assert default_store_uri() == str(tmp_path / "ahlcg" / "lancedb" / "ko")
    monkeypatch.setenv("BGTRANS_LANCEDB_URI", "/x/y")
    assert default_store_uri() == "/x/y"


def test_hydra_store_uri_matches_default(monkeypatch, tmp_path):
    monkeypatch.delenv("BGTRANS_LANCEDB_URI", raising=False)
    monkeypatch.setenv("BGTRANS_DATA_DIR", str(tmp_path))
    clear_settings_cache()
    init_settings_with_defaults()
    try:
        assert get_settings().store.uri == str(tmp_path / "ahlcg" / "lancedb" / "ko")
    finally:
        clear_settings_cache()


def test_normalization_helpers():
    assert (
        build.make_variants("Dr. Henry (Hank) Armitage, Sr.")[0] == "Dr. Henry (Hank) Armitage, Sr."
    )
    assert "Exhaust" in build.make_variants(
        "Exhaust, Exhausted"
    ) and "Exhausted" in build.make_variants("Exhaust, Exhausted")
    assert build.lemma_keys("Deal X damage", build.snowball_key) == []  # 템플릿은 E3가 맡는다
    assert build.lemma_keys("Drawing", build.snowball_key) == ["draw"]
    assert build.lemma_keys("Drawing", build.suffix_key) == ["draw"]
    assert build.first_value(["a", "__CURATED__"]) == "a" and build.first_value("  ") is None


def test_term_matcher_is_case_sensitive_for_proper_nouns():
    g = [
        {"id": "p", "cls": "proper_noun", "source_text": "Hope"},
        {"id": "d", "cls": "game_term", "source_text": "Draw"},
    ]
    m = build.TermMatcher(g)
    assert m.match("You lose hope. Draw 1 card.") == {"d"}
    assert m.match("Hope remains. He draws.") == {"p", "d"}


def test_row_counts_and_manifest(built):
    db = open_store(str(built / "lancedb" / "ko"))
    manifest = json.loads((built / "lancedb" / "ko" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["skipped_tables"].keys() == {"eval_manual20"}
    expected = {
        "glossary": 6, "glossary_tokens": 6, "glossary_desc": 2, "tm": 8, "eval_queries": 2,
        "tm_chunks": manifest["tables"]["tm_chunks"]["rows"],
    }  # fmt: skip
    for name, rows in expected.items():
        assert db.open_table(name).count_rows() == rows == manifest["tables"][name]["rows"]
        assert manifest["tables"][name]["version"] == db.open_table(name).version
    g = manifest["tables"]["glossary"]
    assert g["kept_by_cls"] == {"proper_noun": 3, "keyword": 1, "game_term": 2}
    assert g["unconfirmed_by_cls"] == {"proper_noun": 1} and g["dropped_by_cls"] == {
        "proper_noun": 1
    }
    t = manifest["tables"]["tm"]
    assert (t["generated_rows"], t["no_target_translation"], t["is_eval_query_rows"]) == (9, 1, 3)
    assert t["sources"] == {"term_fixes": {}, "card": 7, "card_traits_dropped": 0, "rule_pairs": 1, "card_text": 0,
                            "manual": 1}  # fmt: skip
    assert manifest["tables"]["tm_chunks"]["docs"] == 5  # 평가 쿼리 행은 청크에 넣지 않는다
    assert manifest["tables"]["eval_queries"]["gold_ids_not_in_glossary"] == 1
    assert "source/queries.json" in manifest["raw_files"]
    assert any(f["path"].endswith("statement_patterns.json") for f in manifest["inputs"]["files"])
    snap = db.open_table("eval_retrieval_snapshot").to_arrow().to_pylist()
    assert {r["config"] for r in snap} == {"E1", "T0-gold", "E5@100", "E5z@100", "E4@100", "C0"}


def test_tm_pattern_ids(built):
    tm = {
        r["id"]: r
        for r in open_store(str(built / "lancedb" / "ko")).open_table("tm").to_arrow().to_pylist()
    }
    assert tm[T5]["pattern_ids"] == ["deal_dmg"]  # if는 2026-12-04 검토에서 문형에서 뺐다
    assert tm[T1]["pattern_ids"] == []
    assert tm[T5]["pn_ids"] == [PN3]  # 큐레이션으로 확정한 고유명사도 잡힌다


def test_glossary_columns(built):
    g = {
        r["id"]: r
        for r in open_store(str(built / "lancedb" / "ko")).open_table("glossary").to_arrow().to_pylist()
    }
    assert g[PN3]["translations"]["ko"] == "로지 경비"  # 큐레이션 확정값을 덧씌운다
    assert PN_UNCONFIRMED not in g  # 확정 전 후보는 용어집에 없다
    assert g[KW1]["translations"]["ko"] == "사냥꾼"
    assert g[GT2]["is_template"] and g[GT2]["lemma_key"] == [] and g[GT2]["lemma_key_suffix"] == []
    assert g[GT1]["definition"] == "Take cards." and g[GT1]["example_tgt"] == "카드 1장을 뽑습니다."
    assert g[GT1]["metadata"]["classified_type"] == "simple"
    assert g[PN1]["lemma_key"] == ["calvin wright"]


def test_array_filter_fts_and_vector_search(built):
    db = open_store(str(built / "lancedb" / "ko"))
    tm = db.open_table("tm")
    rows = (
        tm.search().where(f"array_has_any(pn_ids, ['{PN2}']) AND is_eval_query = false").to_list()
    )
    assert [r["id"] for r in rows] == [T2]  # 태그가 낀 <b>Ghoul Priest</b>도 잡힌다
    assert tm.count_rows("is_eval_query = true") == 3
    assert tm.count_rows(f"id = '{T3}'") == 0  # 한국어 번역이 없는 행
    stemmed = " ".join(
        build.snowball_key(build.norm_tokens("deal damage"))
    )  # source_lemma는 어간 열이다
    hits = (
        tm.search(stemmed, query_type="fts", fts_columns="source_lemma")
        .where("is_eval_query = false")
        .to_list()
    )
    assert {r["id"] for r in hits} == {T2, T5}
    chunks = db.open_table("tm_chunks")
    first = chunks.search().where(f"tm_id = '{T1}' AND chunk_idx = 0").to_list()[0]
    found = (
        chunks.search(np.asarray(first["vector"], dtype=np.float32))
        .metric("cosine")
        .limit(3)
        .to_list()
    )
    assert found[0]["tm_id"] == T1 and found[0]["chunk_idx"] == 0
    pre = chunks.search(np.asarray(first["vector"], dtype=np.float32)).where(
        f"tm_id = '{T2}'", prefilter=True
    )
    assert {r["tm_id"] for r in pre.limit(5).to_list()} == {T2}
    tok = open_store(str(built / "lancedb" / "ko")).open_table("glossary_tokens").to_arrow().to_pylist()
    assert np.asarray(tok[1]["tokens"]).shape == (3, TOKEN)


def test_manual20_loaded_when_file_appears(built):
    eval_dir = built / "eval"
    eval_dir.mkdir()
    write_jsonl(
        eval_dir / "manual20.jsonl",
        [{"qid": "m1", "text": "Draw.", "text_type": "rules", "required_ids": [GT1], "note": ""}],
    )
    assert build.main(build_args(built, built / "curation", "--skip-hash")) == 0
    db = open_store(str(built / "lancedb" / "ko"))
    assert db.open_table("eval_manual20").count_rows() == 1
    assert (
        "eval_manual20" not in json.loads((built / "lancedb" / "ko" / "MANIFEST.json").read_text())["skipped_tables"]
    )


def test_build_fails_loudly_on_missing_or_broken_input(tmp_path):
    cur = make_inputs(tmp_path)
    queries = tmp_path / "raw" / "source" / "queries.json"
    queries.write_text("{broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        build.main(build_args(tmp_path, cur, "--skip-hash"))
    queries.unlink()
    with pytest.raises(FileNotFoundError):
        build.main(build_args(tmp_path, cur, "--skip-hash"))


def test_glossary_change_without_new_term_tokens_stops_build(tmp_path):
    cur = make_inputs(tmp_path)
    path = tmp_path / "generated" / "game_terms" / "ko" / "game_terms_processed.json"
    gt = json.loads(path.read_text(encoding="utf-8"))
    gt.append({"id": "new-term", "source_lang": "en", "source_text": "Up to",
               "translations": {"en": "Up to", "ko": "최대"}, "metadata": {}})  # fmt: skip
    write_json(path, gt)
    with pytest.raises(ValueError, match="build_term_tokens"):
        build.main(build_args(tmp_path, cur, "--skip-hash"))


def test_tm_chunk_without_dense_vector_stops_build(tmp_path):
    cur = make_inputs(tmp_path)
    texts = tmp_path / "generated" / "tm_dense" / "texts.json"
    chunks = json.loads(texts.read_text(encoding="utf-8"))
    t1 = set(build.tm_chunks_of("Calvin Wright draws a card. Then he rests."))
    write_json(texts, ["(바뀐 청크)" if c in t1 else c for c in chunks])
    with pytest.raises(ValueError, match="build_tm_dense"):
        build.main(build_args(tmp_path, cur, "--skip-hash"))


def test_two_processes_from_different_dirs_read_concurrently(built, tmp_path):
    uri = str(built / "lancedb" / "ko")
    code = (
        "import sys; sys.path.insert(0, sys.argv[2]); from src.store import open_store; "
        "db = open_store(sys.argv[1]); import time; time.sleep(0.5); "
        "print(db.open_table('glossary').count_rows(), db.open_table('tm_chunks').search().limit(1).to_arrow().num_rows)"
    )
    procs = []
    for name in ("a", "b"):
        cwd = tmp_path / name
        cwd.mkdir()
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", code, uri, str(ROOT)],
                cwd=cwd,
                stdout=subprocess.PIPE,
                text=True,
            )
        )
    outs = [p.communicate(timeout=120)[0].strip() for p in procs]
    assert [p.returncode for p in procs] == [0, 0]
    assert outs == ["6 1", "6 1"]


@pytest.mark.integration
def test_shared_db_row_counts_match_stats():
    uri = default_store_uri()
    if not Path(uri).is_dir():
        pytest.skip(f"공용 DB가 아직 없다: {uri}")
    db = open_store(uri)
    data_dir = Path(uri).parents[1]  # $DATA/lancedb/<lang>
    n_glossary = db.open_table("glossary").count_rows()
    assert db.open_table("glossary_tokens").count_rows() == n_glossary
    stats_path = data_dir / "raw" / "source" / "stats.json"  # 평가 사본은 선택(처음부터 만든 DB에는 없다)
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        assert db.open_table("eval_queries").count_rows() == stats["queries_total"]
    assert "pattern_ids" in db.open_table("tm").schema.names

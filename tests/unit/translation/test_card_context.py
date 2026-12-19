"""카드 문맥: 로더의 칸 순서·카드 메타데이터, 문맥 줄, 같은 문서의 이름 번역 전달, 자기 카드 이름 항목."""

import json

from src.core.types import RAGContext, RAGEntry, TranslationItem
from src.translation.batch import with_card_name
from src.translation.loaders import CardsLoader
from src.translation.pipeline import add_card_names
from src.translation.prompt.features import _extract_context_lines

CARD = {
    "code": "11515",
    "name": "Caught in the Crossfire",
    "type_code": "treachery",
    "traits": "Hazard.",
    "encounter_code": "one_last_job",
    "text": "<b>Revelation</b> - Put Caught in the Crossfire into play in your threat area.",
    "flavor": "Bullets fly.",
}


def test_loader_puts_name_first_and_attaches_card(tmp_path):
    src = tmp_path / "cards.json"
    src.write_text(json.dumps([CARD]), encoding="utf-8")
    items = CardsLoader.load(src)
    assert [i.metadata["target_field"] for i in items] == ["name", "text", "flavor", "traits"]
    card = items[1].metadata["card"]
    assert card["name"] == "Caught in the Crossfire" and card["type_code"] == "treachery"
    assert set(card["body"]) == {"text", "flavor"}


def test_loader_skips_already_translated_name(tmp_path):
    src = tmp_path / "cards.json"
    src.write_text(json.dumps([{**CARD, "name": "포화에 휘말리다", "real_name": CARD["name"]}]), encoding="utf-8")
    items = CardsLoader.load(src)
    assert "name" not in [i.metadata["target_field"] for i in items]
    assert items[0].metadata["card"]["name_translation"] == "포화에 휘말리다"


def test_context_lines_show_other_fields_not_current():
    card = {"name": CARD["name"], "type_code": "treachery", "body": {"text": CARD["text"], "flavor": "Bullets fly."}}
    lines = "\n".join(_extract_context_lines({"card": card, "target_field": "text"}))
    assert "- **Card Name**: Caught in the Crossfire" in lines
    assert "- **Translating**: front-side card text" in lines
    assert "front-side flavor text: Bullets fly." in lines
    assert "Revelation" not in lines  # 번역 중인 칸은 다시 보이지 않는다


def test_name_from_same_document_reaches_later_fields():
    item = TranslationItem(id="11515.text", text="x", text_type="rules",
                           metadata={"target_key": "11515", "card": {"name": CARD["name"]}})  # fmt: skip
    out = with_card_name(item, {"11515": "포화에 휘말리다"})
    assert out.metadata["card"]["name_translation"] == "포화에 휘말리다"
    assert "name_translation" not in item.metadata["card"]  # 원래 항목은 그대로
    assert with_card_name(item, {}) is item


def test_document_card_names_go_first_own_name_left_out():
    rag = RAGContext(proper_nouns=[RAGEntry(source="Gang Enforcer", translation="갱단 집행자"),
                                   RAGEntry(source="caught in the crossfire", translation="옛 번역"),
                                   RAGEntry(source="Ruby Standish", translation="루비 스탠디시")])  # fmt: skip
    meta = {"target_field": "text",
            "card": {"name": CARD["name"], "name_translation": "포화에 휘말리다"},
            "document_card_names": {CARD["name"]: "포화에 휘말리다", "Gang Enforcer": "갱단 집행자",
                                    "La Bella Luna": "라 벨라 루나"}}  # fmt: skip
    add_card_names(rag, meta, "Discard <<포화에 휘말리다>>. <<갱단 집행자>> attacks.")
    # 자기 이름은 문맥 칸에만 있고, 검색 결과의 같은 이름(옛 번역)도 빠진다
    assert [(e.source, e.translation, e.raw.get("origin")) for e in rag.proper_nouns] == [
        ("Gang Enforcer", "갱단 집행자", "document_card"),  # 검색 결과의 같은 이름은 빠진다
        ("Ruby Standish", "루비 스탠디시", None),
    ]
    # 이름 칸 자체를 번역할 때는 자기 이름을 넣지 않는다
    rag2 = RAGContext()
    add_card_names(rag2, {**meta, "target_field": "name"}, "")
    assert rag2.proper_nouns == []


# --- 카드 이름 따옴표(규칙문 후처리) ---
from src.translation.preprocess import card_name_quotes, quote_card_names, quote_line  # noqa: E402

CARDS = frozenset({"갱단 집행자", "세이디 셸던", "몬터레이 잭", "잘 봐!", "악몽의 구체", "어두운 통찰"})
Q = ("‘", "’")


def test_card_name_quotes_per_line_skip_list_contexts():
    pre = (
        "Spawn <<갱단 집행자>> at Hibb's.\n"
        "<b>Deckbuilding Requirements</b>: <<세이디 셸던>>, Random basic weakness.\n"
        "<<몬터레이 잭>> deck only. <<결속>>(<<악몽의 구체>>). Commit <<잘 봐!>>."
    )
    assert card_name_quotes(pre, CARDS) == [{"갱단 집행자": Q}, {}, {"잘 봐!": ("“", "”")}]
    assert card_name_quotes('act 2a - "<<세이디 셸던>>"', CARDS) == [{"세이디 셸던": Q}]


def test_same_name_in_list_line_and_sentence():
    # 05004: 덱 구성 요구조건 목록에는 따옴표 없이, 추가 준비 문장에는 따옴표
    pre = "<b>Deckbuilding Requirements</b>: <<어두운 통찰>>, 1 random basic weakness.\n" \
          "<b>Additional Setup</b>: You begin each game with <<어두운 통찰>> in your opening hand."  # fmt: skip
    lines = card_name_quotes(pre, CARDS)
    out = quote_card_names("<b>덱 구성 요구조건</b>: 어두운 통찰, 무작위 기본 약점 1장.\n"
                           "<b>추가 준비</b>: 매 게임 어두운 통찰을 시작 손에 추가로 가지고 시작합니다.", lines)  # fmt: skip
    assert out.split("\n")[0].endswith(": 어두운 통찰, 무작위 기본 약점 1장.")
    assert "‘어두운 통찰’을" in out.split("\n")[1]


def test_quote_line_wraps_once_and_normalizes():
    quotes = {"갱단 집행자": Q, "세이디 셸던": Q}
    out = quote_line("갱단 집행자를 출현시킵니다. '세이디 셸던'에게 ‘갱단 집행자’가", quotes)
    assert out == "‘갱단 집행자’를 출현시킵니다. ‘세이디 셸던’에게 ‘갱단 집행자’가"
    assert quote_line("큰갱단 집행자", quotes) == "큰갱단 집행자"  # 더 긴 낱말의 일부
    # 큰따옴표로 감싼 카드 이름(주요목적 참조)도 ‘ ’로 바꾼다
    assert quote_line("주요목적 2a - “세이디 셸던”을", quotes) == "주요목적 2a - ‘세이디 셸던’을"


def test_context_block_has_own_name_translation_only():
    meta = {"target_field": "text", "card": {"name": "Sadie Sheldon", "name_translation": "세이디 셸던"},
            "document_card_names": {"Gang Enforcer": "갱단 집행자"}}  # fmt: skip
    lines = "\n".join(_extract_context_lines(meta))
    assert "- **Card Name**: Sadie Sheldon → 세이디 셸던" in lines  # 자기 이름 번역은 문맥 칸 한 곳에만
    assert "갱단 집행자" not in lines  # 다른 카드 이름 번역은 고유명사 칸에
    # 이름 칸 자체를 번역할 때는 번역을 보이지 않는다
    assert "→" not in "\n".join(_extract_context_lines({**meta, "target_field": "name"}))


# --- 문서 안 TM ---
from src.translation.batch import doc_tm_row  # noqa: E402
from src.translation.pipeline import (  # noqa: E402
    TM_TOTAL_MAX,
    add_document_tm,
    document_tm_entries,
)
from src.translation.prompt.builder import PromptBuilder  # noqa: E402

SADIE = "Sadie Sheldon gains: Spend up to 4 resources: Parley. Test [willpower] or [combat] (5)."
NAOMI = "Naomi O'Bannion gains: Spend up to 4 resources: Parley. Test [intellect] or [agility] (5)."


def test_document_tm_picks_similar_same_type_only():
    pool = [
        {"item_id": "11506.text", "en": SADIE, "target": "‘세이디 셸던’은 다음을 획득합니다", "text_type": "rules"},
        {"item_id": "11506.flavor", "en": SADIE, "target": "플레이버", "text_type": "flavor"},
        {"item_id": "11512.text", "en": "Hunter. Prey - Most clues.", "target": "사냥꾼.", "text_type": "rules"},
    ]
    got = document_tm_entries({"document_tm": pool}, NAOMI, "rules")
    assert [e.raw["item_id"] for e in got] == ["11506.text"]
    assert got[0].raw["slot"] == "document" and got[0].score >= 0.5


def test_add_document_tm_goes_first_and_keeps_total_cap():
    rag = RAGContext(tm=[RAGEntry(source=f"s{i}", translation=f"t{i}") for i in range(TM_TOTAL_MAX)])
    doc = [RAGEntry(source=SADIE, translation="가", raw={"slot": "document", "item_id": "x"})]
    add_document_tm(rag, doc)
    assert rag.tm[0].raw["slot"] == "document" and len(rag.tm) == TM_TOTAL_MAX


def test_doc_tm_row_skips_names_and_traits():
    assert doc_tm_row("a.name", "X", "엑스", "name", "name") is None
    assert doc_tm_row("a.traits", "Hazard.", "위기.", "name", "traits") is None
    assert doc_tm_row("a.text", "Draw.", "", "rules", "text") is None
    assert doc_tm_row("a.text", "Draw.", "뽑습니다.", "rules", "text")["item_id"] == "a.text"


def test_prompt_marks_document_tm():
    rag = RAGContext(tm=[RAGEntry(source=SADIE, translation="가", raw={"slot": "document", "item_id": "x"}),
                         RAGEntry(source="Draw 1 card.", translation="카드를 1장 뽑습니다.")])  # fmt: skip
    block = PromptBuilder._format_p2_tm_block(rag, lang_src="en", lang_tgt="ko")
    assert block.startswith("**Earlier translations in this document**")
    assert block.index("**Official precedents**:") > block.index(SADIE)


def test_translate_fields_and_official_seed_document_tm(tmp_path):
    from src.translation.batch import official_doc_tm

    cards = [
        {**CARD, "real_name": CARD["name"], "name": "포화에 휘말리다", "translate_fields": ["flavor"],
         "official": {"text": "<b>폭로</b> - ‘포화에 휘말리다’를 …"},
         "document_official": [{"code": "x1", "field": "back_text", "en": "Spawn it.", "target": "출현시킵니다."}]},
    ]  # fmt: skip
    src = tmp_path / "doc.json"
    src.write_text(json.dumps(cards), encoding="utf-8")
    items = CardsLoader.load(src)
    assert [i.metadata["target_field"] for i in items] == ["flavor"]  # 공식 번역이 있는 칸·이름은 만들지 않는다
    assert items[0].metadata["card"]["name_translation"] == "포화에 휘말리다"
    rows = {r["item_id"]: r for r in official_doc_tm(items)}
    assert rows["11515.text#official"]["en"] == CARD["text"] and rows["11515.text#official"]["text_type"] == "rules"
    assert rows["x1.back_text#official"]["target"] == "출현시킵니다."


def test_refused_item_is_recorded_and_batch_continues(tmp_path):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    from src.core.types import TranslationResult
    from src.translation.batch import BatchTranslator
    from src.translation.result_store import ResultStore

    class Pipe:
        def translate_item(self, item):
            if item.id == "a.flavor":
                raise UnexpectedModelBehavior("Received empty model response")
            return TranslationResult(item_id=item.id, translated_text="번역", text_type=item.text_type)

    items = [TranslationItem(id=i, text="x", text_type="flavor", metadata={"target_field": "flavor", "target_key": i[0]})
             for i in ("a.flavor", "b.flavor")]  # fmt: skip
    store = ResultStore(tmp_path / "out.jsonl")
    BatchTranslator(Pipe(), store).translate_batch(items, resume=False)
    rows = {r.item_id: r for r in store.read_all()}
    assert rows["a.flavor"].error.startswith("UnexpectedModelBehavior") and rows["a.flavor"].translated_text is None
    assert rows["b.flavor"].translated_text == "번역"


def test_loose_proper_nouns_go_to_conditional_block():
    from src.retrieval.retrieve import name_in_case

    text = "The more the locals trust you, the better you will understand Hemlock Isle's nature."
    assert not name_in_case("The Locals", text)
    assert name_in_case("Hemlock Isle", text)
    assert name_in_case("The Locals", "Search for the Locals encounter set.")
    rag = RAGContext(proper_nouns=[RAGEntry(source="Hemlock Isle", translation="헴록 섬", raw={"name_case": True}),
                                   RAGEntry(source="The Locals", translation="인스머스 토박이", raw={"name_case": False})])  # fmt: skip
    block = PromptBuilder(templates_dir="markdown_and_prompt")._format_p1_block(rag, text)
    head, cond = block.split("**Possible Names (conditional, not mandatory)**")
    assert "헴록 섬" in head and "인스머스" not in head
    assert "The Locals = 인스머스 토박이" in cond


def test_names_pass_then_names_reach_other_documents(tmp_path):
    from src.core.types import TranslationResult
    from src.translation.batch import BatchTranslator, load_known_names
    from src.translation.result_store import ResultStore

    seen = []

    class Pipe:
        def translate_item(self, item):
            seen.append((item.id, dict(item.metadata.get("document_card_names") or {})))
            return TranslationResult(item_id=item.id, translated_text=f"T({item.text})", text_type=item.text_type)

    def doc(code, name, text):
        return [
            TranslationItem(id=f"{code}.name", text=name, text_type="name", metadata={"target_field": "name", "target_key": code}),
            TranslationItem(id=f"{code}.text", text=text, text_type="rules", metadata={"target_field": "text", "target_key": code}),
        ]

    out = tmp_path / "out"
    out.mkdir()
    a, b = ResultStore(out / "a.jsonl"), ResultStore(out / "b.jsonl")
    # 1) 이름만: 문서 a의 이름 칸만 번역된다
    BatchTranslator(Pipe(), a).translate_batch(doc("1", "Slimy Streets", "Move."), resume=True, names_only=True)
    assert [r.item_id for r in a.read_all()] == ["1.name"]
    # 2) 문서 b 전체: a에서 번역한 이름이 바탕으로 들어가고, b 자신의 이름이 그 위에 더해진다
    known, split = load_known_names([out], exclude=out / "b.jsonl")
    assert known == {"Slimy Streets": "T(Slimy Streets)"} and split == 0
    seen.clear()
    BatchTranslator(Pipe(), b).translate_batch(doc("2", "Main Street", "Connected to Slimy Streets."), resume=True,
                                               known_names=known)  # fmt: skip
    assert seen[-1] == ("2.text", {"Slimy Streets": "T(Slimy Streets)", "Main Street": "T(Main Street)"})
    # 같은 영어 이름이 갈리면 먼저 읽은 값과 갈린 수
    ResultStore(out / "c.jsonl").append(
        ResultStore(out / "a.jsonl").read_all()[0].__class__(
            item_id="9.name", en_text="Slimy Streets", translated_text="other", text_type="name",
            source_file="c", dataset_type="cards", target_field="name", target_key="9"))  # fmt: skip
    known, split = load_known_names([out])
    assert known["Slimy Streets"] == "T(Slimy Streets)" and split == 1


def test_name_item_sees_earlier_names_sharing_words():
    rag = RAGContext()
    meta = {"target_field": "name", "document_card_names": {
        "The Anomaly Spreads": "変異は広がる", "Quarantine Zone": "隔離区域", "The Crater": "クレーター"}}  # fmt: skip
    add_card_names(rag, meta, "The Anomaly Swells", "The Anomaly Swells")
    assert [(e.source, (e.raw or {}).get("name_case")) for e in rag.proper_nouns] == [("The Anomaly Spreads", False)]
    # 이름 칸이 아니면 넣지 않는다(표지로 나온 것만)
    rag = RAGContext()
    add_card_names(rag, {**meta, "target_field": "text"}, "The Anomaly Swells.", "The Anomaly Swells.")
    assert rag.proper_nouns == []


def test_later_fields_see_earlier_translations_of_the_same_card():
    from src.core.types import TranslationResult
    from src.translation.batch import BatchTranslator
    from src.translation.result_store import ResultStore

    prompts = {}

    class Pipe:
        def translate_item(self, item):
            prompts[item.id] = "\n".join(_extract_context_lines(item.metadata))
            return TranslationResult(item_id=item.id, translated_text=f"T({item.text})", text_type=item.text_type)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "cards.json"
        src.write_text(json.dumps([{**CARD, "back_text": "Flip it.", "back_flavor": "Gone."}]), encoding="utf-8")
        items = CardsLoader.load(src)
        BatchTranslator(Pipe(), ResultStore(Path(d) / "o.jsonl")).translate_batch(items, resume=False)
    order = [i.metadata["target_field"] for i in items]
    assert order.index("text") < order.index("back_text")
    back = prompts["11515.back_text"]
    assert "Already translated on this card" in back
    assert f"front-side card text: T({CARD['text']})" in back and "front-side flavor text: T(Bullets fly.)" in back
    assert f"- **Card Name**: {CARD['name']} → T({CARD['name']})" in back  # 이름 번역은 Card Name 줄에
    assert "Already translated" not in prompts["11515.name"]


def test_by_field_orders_fields_across_cards():
    from src.translation.loaders import by_field

    def it(code, field):
        return TranslationItem(id=f"{code}.{field}", text="x", text_type="rules", metadata={"target_field": field})

    items = [it("1", "name"), it("1", "text"), it("1", "back_text"), it("2", "name"), it("2", "text")]
    assert [i.id for i in by_field(items)] == ["1.name", "2.name", "1.text", "2.text", "1.back_text"]


def test_by_side_puts_back_name_after_front():
    from src.translation.loaders import by_side

    def it(code, field):
        return TranslationItem(id=f"{code}.{field}", text="x", text_type="rules",
                               metadata={"target_field": field, "target_key": code})  # fmt: skip

    items = [it("1", f) for f in ("name", "back_name", "text", "flavor", "back_text")] + [it("2", "name"), it("2", "text")]
    assert [i.id for i in by_side(items)] == ["1.name", "1.text", "1.flavor", "1.back_name", "1.back_text", "2.name", "2.text"]


def test_latin_left_ignores_markup_and_annotations():
    from src.translation.pipeline import latin_left

    t = "<b>強制</b> – [[多重体]]<Manifold>の敵。[action]: 『It’s got me!』と<b>Blob X</b>。M1918 BAR"
    assert latin_left(t) == ["It’s", "got", "Blob", "BAR"]


def test_decided_names_are_reused_not_retranslated(tmp_path):
    from src.core.types import TranslationResult
    from src.translation.batch import BatchTranslator
    from src.translation.result_store import ResultStore

    calls = []

    class Pipe:
        def confirmed_name(self, text):
            return "公式名" if text == "Official" else None

        def translate_item(self, item):
            calls.append(item.id)
            return TranslationResult(item_id=item.id, translated_text=f"T{len(calls)}", text_type=item.text_type)

    def it(code, text):
        return TranslationItem(id=f"{code}.back_name", text=text, text_type="name",
                               metadata={"target_field": "back_name", "target_key": code})  # fmt: skip

    items = [it("1", "Quarantine Zone"), it("2", "Quarantine Zone"), it("3", "Slimy Streets"), it("4", "Official")]
    store = ResultStore(tmp_path / "o.jsonl")
    BatchTranslator(Pipe(), store).translate_batch(items, resume=False, known_names={"Slimy Streets": "ぬめる街路"})
    rows = {r.item_id: r.translated_text for r in store.read_all()}
    # 같은 문서 앞쪽 이름과 다른 문서 이름은 재사용, 확정 사전 이름은 파이프라인(바로 옮기기)으로
    assert calls == ["1.back_name", "4.back_name"]
    assert rows == {"1.back_name": "T1", "2.back_name": "T1", "3.back_name": "ぬめる街路", "4.back_name": "T2"}


def test_stemming_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    from src.retrieval.normalize import snowball_key

    words = ("investigations", "connecting", "revelations", "hopelessness", "generalization") * 40
    expected = snowball_key(words)
    with ThreadPoolExecutor(16) as pool:
        assert all(r == expected for r in pool.map(lambda _: snowball_key(words), range(400)))

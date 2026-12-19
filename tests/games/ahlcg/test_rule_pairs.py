import numpy as np

from games.ahlcg.adapters.rule_pairs import (
    align_monotonic,
    faq_candidates,
    faq_entries_en,
    faq_entries_tgt,
    match_best,
    rule_sections,
)


def test_rule_sections_drop_link_only_and_source_notes():
    page = (
        '<h2 id="A">A</h2><p>(Added in FAQ, section x, v2.5) The collection exists.</p>'
        '<p>추가 참고: <a href="n.html">규칙 보충 해설 (1.5)</a></p>'
        '<li class="example tfa">Use [free] <b>here</b>.</li>'
        '<h2 id="B">B</h2><p>See <a href="#A">A</a> for how engaging enemies works.</p>'
    )
    s = rule_sections(page)
    assert [b.text for b in s["A"]] == ["The collection exists.", "Use [free] here."]
    assert s["A"][1].classes == ["example", "tfa"]
    assert [b.text for b in s["B"]] == ["See A for how engaging enemies works."]


def test_align_monotonic_keeps_order_and_skips():
    sim = np.array([[0.9, 0.1, 0.1], [0.1, 0.2, 0.8], [0.1, 0.7, 0.1]])
    # (1,2)와 (2,1)은 순서가 엇갈리므로 둘 중 더 높은 쪽만 남는다
    assert [(i, j) for i, j, _ in align_monotonic(sim, 0.5)] == [(0, 0), (1, 2)]


def test_match_best_is_one_to_one_above_threshold():
    sim = np.array([[0.9, 0.8], [0.85, 0.3]])
    assert [(i, j) for i, j, _ in match_best(sim, 0.5)] == [(0, 0)]
    assert match_best(sim, 0.95) == []


def test_faq_entries_and_candidates():
    page = (
        '<h4><a href="/card/01001" data-code="01001" class="card-tip card-name">Roland</a></h4>'
        '<div class="review-text2"><ul><li><strong>Q:</strong> Can I? <strong>A:</strong> Yes. '
        "(Official FAQ v2.5, February 2026)</li></ul></div>"
        '<time datetime="2026-02-22T01:22:53+00:00">2/22/26</time>'
    )
    en = faq_entries_en(page)
    assert en == [{"code": "01001", "text": "Q: Can I? A: Yes.", "updated": "2026-02-22"}]
    tgt = faq_entries_tgt({
        "코_0000": {"card_list": ["01001"], "text": "됩니다."},
        "던_0002": {"card_list": ["02001"], "question_text": "되나요?", "answer_text": "네."},
    })  # fmt: skip
    assert tgt[1]["text"] == "Q: 되나요? A: 네."
    assert faq_candidates(en, tgt) == {"01001": ([0], [0])}

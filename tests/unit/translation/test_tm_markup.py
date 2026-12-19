from src.translation.prompt.builder import strip_tm_markup


def test_strips_html_and_markdown_but_keeps_markers():
    text = "<b>Forced</b> - <i>Draw</i> **one** _card_.<br>Put <<Ruth>> on [[Cultist]] and _*Hunter*_ [ICON_1]."
    assert (
        strip_tm_markup(text)
        == "Forced - Draw one card.\nPut <<Ruth>> on [[Cultist]] and _*Hunter*_ [ICON_1]."
    )


def test_keeps_snake_case_words():
    assert strip_tm_markup("a some_word_here b") == "a some_word_here b"

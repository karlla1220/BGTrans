from games.ahlcg.adapters.rulebook_md import rules_markdown


def test_rules_markdown_headings_lists_quotes_and_unclosed_p():
    page = (
        '<h1 id="rop">TOC</h1><nav><a href="#A">A</a></nav>'
        '<h2 id="A">Alert (added in <em>TFA</em>)</h2>'
        "<p>First paragraph.<p>Second <b>bold</b> one."
        "<ul><li>Item one.</li><li>Item [free] two.</li></ul>See also: B."
        "<blockquote><em>A quote.</em><br>– <cite>Someone</cite></blockquote>"
        '<footer><p>Contact us.</p></footer><div class="modal">Modal title</div>'
    )
    md = rules_markdown(page)
    assert md == (
        "## Alert (added in _TFA_)\n\nFirst paragraph.\n\nSecond **bold** one.\n\n"
        "- Item one.\n- Item [free] two.\n\nSee also: B.\n\n> _A quote._\n> – _Someone_\n"
    )

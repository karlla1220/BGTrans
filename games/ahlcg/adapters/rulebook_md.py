"""규칙 참조 안내서 html(ArkhamDB `/rules`, 한국어판 허브 `raw/rule_reference.html`)을 마크다운으로 옮긴다.

제목(`h1`~`h4`)은 `#`, 문단은 빈 줄로 나눈 문단, 목록(`li`)은 `- `, 인용(`blockquote` 안)은 `> `로 쓴다.
문단은 블록 태그 경계로 나눈다(`games.ahlcg.adapters.rule_pairs.fragments`, 닫히지 않은 `<p>`도 끊는다).
굵게·기울임·링크는 마크다운 표기로 남긴다. 목차(`id="rop"`)와 그 앞의 머리말은 뺀다.
"""

from __future__ import annotations

import html
import re

from games.ahlcg.adapters.rule_pairs import fragments, strip_noise

HEADING_RE = re.compile(r"<(h[1-4])\b[^>]*>(.*?)</\1>", re.S)


def inline_md(fragment: str) -> str:
    s = re.sub(r"<br\s*/?>", "  \n", fragment)
    s = re.sub(r"<(b|strong)\b[^>]*>(.*?)</\1>", r"**\2**", s, flags=re.S)
    s = re.sub(r"<(i|em|cite)\b[^>]*>(.*?)</\1>", r"_\2_", s, flags=re.S)
    s = re.sub(r'<a\b[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r"[\2](\1)", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\*\*\s*\*\*|__", "", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()


def rules_markdown(page: str) -> str:
    """페이지 전체를 마크다운 문자열로. 본문은 목차(`id="rop"`) 다음 첫 제목부터다."""
    body = strip_noise(page)
    toc = re.search(r'<h1[^>]*id="rop"', body)
    if toc:
        nav_end = body.find("</nav>", toc.end())
        body = body[nav_end if nav_end >= 0 else toc.end() :]
    lines: list[str] = []
    pos = 0
    for h in [*HEADING_RE.finditer(body), None]:
        for frag, tag, _attrs, depth in fragments(body[pos : h.start() if h else len(body)]):
            text = inline_md(frag)
            if not text:
                continue
            prefix = "> " if depth else ("- " if tag == "li" else "")
            if prefix != "- " and lines and lines[-1].startswith("- "):
                lines.append("")  # 목록 뒤 문단이 목록 항목에 붙지 않게
            lines.append(prefix + text.replace("\n", "\n" + prefix))
            if prefix != "- ":
                lines.append("")
        if h is None:
            break
        lines.extend(["", f"{'#' * int(h.group(1)[1])} {inline_md(h.group(2))}", ""])
        pos = h.end()
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip() + "\n"

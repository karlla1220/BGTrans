"""게임 용어 쓰임새(`usage_pattern`)를 프롬프트가 쓰는 틀과 메모로 나눈다(검색 시점, DB는 문자열 그대로)."""

from __future__ import annotations

import re


def usage_fields(usage: str) -> tuple[list[str], str | None]:
    """용어집 `usage_pattern` 문자열을 (틀 목록, 메모)로 나눈다.

    저장 형식은 `영어 → 대상 / 영어 → 대상 (메모)`다. 화살표가 있는 조각마다 새 틀이고, 화살표 없는 조각은 앞 틀의
    선택지(`/`)로 붙는다. 끝에 띄어 쓴 괄호 안에 대상 언어 글자(한글·가나·한자)가 있으면(`(instead를 효과 앞으로 옮긴다)`) 메모다.
    붙여 쓴 괄호(`장소에(서)`)와 틀 앞의 괄호(`(즉시) 주요사건`)는 틀의 일부다. 화살표가 하나도 없으면(번역 없는
    영어 예) 틀이 없다.
    """
    s = usage.strip()
    note = None
    if s.endswith(")"):
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(s[i], 0)
            if depth == 0:
                inner, rest = s[i + 1 : -1], s[:i].rstrip()
                # 대상 틀 자체가 괄호인 경우(`(Max once per game.) → (게임당 최대 1번.)`)는 메모가 아니다
                if (
                    i > 0
                    and s[i - 1] == " "
                    and re.search(r"[가-힣\u3040-\u30ff\u4e00-\u9fff]", inner)  # 한글·가나·한자
                    and not rest.endswith("→")
                ):
                    note, s = inner.strip(), rest
                break
    patterns: list[str] = []
    for seg in s.split(" / "):
        if "→" in seg or not patterns:
            patterns.append(seg.strip())
        else:
            patterns[-1] += " / " + seg.strip()
    patterns = [re.sub(r"\s*→\s*", " ⇒ ", p) for p in patterns if "→" in p]
    return patterns, note

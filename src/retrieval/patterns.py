"""규칙 문형(`games/<game>/data/statement_patterns.json`) 매칭. TM 적재(`pattern_ids` 열)와 질의 쪽이 같은 함수를 쓴다."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.retrieval.normalize import clean_text

Patterns = tuple[tuple[str, re.Pattern], ...]


def load_patterns(path: Path) -> Patterns:
    data = json.loads(path.read_text(encoding="utf-8"))
    return tuple((p["id"], re.compile(p["match"])) for p in data["patterns"])


def load_pattern_specs(path: Path) -> dict[str, dict]:
    """문형 id → 사양(en 틀, 언어별 틀, note). 프롬프트의 문형 틀 칸이 쓴다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data["patterns"]}


def match_patterns(text: str, patterns: Patterns) -> list[str]:
    """영어 문장에 걸린 문형 id(사양 파일 순서). HTML 태그와 `[[ ]]`를 걷어 낸 글자로 찾는다."""
    t = clean_text(text)
    return [pid for pid, rx in patterns if rx.search(t)]

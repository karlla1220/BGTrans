"""Pre- and postprocessing as pure functions: config → functions → results."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from src.data_generation.keywords import _is_curated


@dataclass
class PreprocessResult:
    """Result of preprocessing with icon mappings."""

    processed_text: str
    icon_map: dict[str, str]
    # 규칙문에서 감쌀 카드 이름: 원문 줄마다 {번역: (여는 부호, 닫는 부호)}. 후처리 `quote_card_names`가 쓴다
    card_quotes: list[dict[str, tuple[str, str]]] = field(default_factory=list)
    # 대치한 번역 → 원문에 나온 영어(`SOURCE_ANNOTATION_LANGS`만). 후처리 `annotate_sources`가 쓴다
    annotations: dict[str, str] = field(default_factory=dict)


@dataclass
class PreprocessConfig:
    """Preprocessing configuration loaded once at initialization.

    Note: Stores icon_pattern_str instead of compiled regex for deep copy compatibility.
    Pattern is compiled on-demand via icon_pattern property.
    All mappings are language-agnostic - target language is specified at runtime.
    """

    icon_pattern_str: str  # Store pattern string, not compiled regex
    icon_placeholder_map: dict[str, str]
    placeholder_icon_map: dict[str, str]
    proper_nouns: list[dict]  # Contains source_text and translations dict
    keywords: list[dict]  # 특성(games/<game>/data/traits.json): source_text, translations
    ability_keywords: list[dict] = field(
        default_factory=list
    )  # games/<game>/data/ability_keywords.json
    keyword_forms: dict = field(
        default_factory=dict
    )  # 형태 사양 games/<game>/data/keyword_forms.json
    # 고유명사 번역을 나누는 항목 메타데이터 키(좁은 범위부터). 게임 프로필 `term_scope.proper_noun`
    proper_noun_scope: tuple[str, ...] = ()

    @property
    def icon_pattern(self) -> re.Pattern:
        """Compile icon pattern on-demand (cached by Python)."""
        return (
            re.compile(self.icon_pattern_str)
            if self.icon_pattern_str
            else re.compile(r"^$NOTHING$")
        )

    def get_keyword_mapping(self, lang_tgt: str) -> dict[str, str]:
        """특성 원문 → 대상 언어 번역. 확정값만 쓴다(`_confirmed_value`)."""
        return _confirmed_mapping(self.keywords, lang_tgt)

    def get_ability_keyword_mapping(self, lang_tgt: str) -> dict[str, tuple[str, str]]:
        """능력 키워드 원문 → (번역, 형태). 확정값만 쓴다."""
        forms = {k["source_text"]: k["metadata"]["form"] for k in self.ability_keywords}
        return {
            src: (tgt, forms[src])
            for src, tgt in _confirmed_mapping(self.ability_keywords, lang_tgt).items()
        }

    def get_proper_noun_mapping(self, lang_tgt: str) -> dict[str, str]:
        """고유명사 원문 → 대상 언어 번역. 확정값만 쓴다(`_confirmed_value`)."""
        return _confirmed_mapping(self.proper_nouns, lang_tgt)

    def get_card_name_targets(self, lang_tgt: str) -> frozenset[str]:
        """카드 이름인 고유명사(`metadata.category == "card_name"`)의 확정 번역."""
        cards = [
            k for k in self.proper_nouns if (k.get("metadata") or {}).get("category") == "card_name"
        ]
        return frozenset(_confirmed_mapping(cards, lang_tgt).values())

    def for_scope(self, values: Mapping[str, object]) -> PreprocessConfig:
        """항목 범위(예: 조우 세트·팩)에서 쓰인 공식 번역으로 고친 설정. 공식 번역이 갈린 이름만 바뀐다.

        `proper_noun_scope`의 키를 차례로 보고, 그 값으로 쓰인 번역이 있는 첫 범위의 다수결을 고른다.
        어느 범위에도 없으면 게임 전체 다수결(생성 파일 값)을 둔다. 큐레이션이 덮은 표기는 그대로다.
        """
        keys = [(k, values[k]) for k in self.proper_noun_scope if values.get(k)]
        if not keys:
            return self
        nouns = [_scoped_item(x, keys) for x in self.proper_nouns]
        if all(a is b for a, b in zip(nouns, self.proper_nouns, strict=True)):
            return self
        return replace(self, proper_nouns=nouns)


def _scoped_item(item: dict, keys: list[tuple[str, object]]) -> dict:
    """`metadata.scoped`(언어 → [{범위 키…, text, n}])에서 `keys` 범위의 다수결 번역을 고른 항목."""
    scoped = (item.get("metadata") or {}).get("scoped")
    if not scoped:
        return item
    translations = item["translations"]
    for lang, uses in scoped.items():
        if not isinstance(translations.get(lang), str):  # 큐레이션 표기(리스트)는 두기
            continue
        for key, value in keys:
            counts = Counter()
            for u in uses:
                if u.get(key) == value:
                    counts[u["text"]] += u["n"]
            if counts:
                pick = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                if pick != translations[lang]:
                    translations = {**translations, lang: pick}
                break
    return item if translations is item["translations"] else {**item, "translations": translations}


def _confirmed_value(val) -> str | None:
    """확정값: 문자열(공식 번역) 또는 큐레이션을 마친 리스트(`[선택, 후보…, "__CURATED__"]`)의 첫 값.

    확정 전 후보 리스트는 None이다.
    """
    if isinstance(val, list):
        return val[0] if _is_curated(val) and len(val) > 1 else None
    return val or None


def _confirmed_mapping(items: list[dict], lang_tgt: str) -> dict[str, str]:
    mapping = {}
    for k in items:
        source = k.get("source_text")
        target = _confirmed_value(k.get("translations", {}).get(lang_tgt))
        if source and target:
            mapping[source] = target
    return mapping


# ============================================================================
# Pure Functions - New functional API
# ============================================================================


def _is_override(curation_item: dict, lang: str) -> bool:
    """공식 번역을 일부러 덮어쓰는 큐레이션(`metadata.override.<lang>`, 사람이 정한 표기 결정)."""
    return bool(((curation_item.get("metadata") or {}).get("override") or {}).get(lang))


def superseded_curations(base: list[dict], curation: list[dict]) -> list[tuple[str, str, str, str]]:
    """공식 번역이 생겨 물러나는 큐레이션: (영어, 언어, 큐레이션 값, 공식 값). `override` 표시 항목은 빼고 센다."""
    by_id = {x["id"]: x for x in base}
    out = []
    for c in curation:
        target = by_id.get(c["id"])
        for lang, val in c["translations"].items():
            mine = _confirmed_value(val) if lang != "en" else None
            official = (target or {}).get("translations", {}).get(lang)
            if (
                mine is not None
                and isinstance(official, str)
                and official
                and not _is_override(c, lang)
            ):
                out.append((c["source_text"], lang, mine, official))
    return out


def _overlay_confirmed(base: list[dict], curation: list[dict]) -> list[dict]:
    """큐레이션 파일의 확정값(언어별)을 같은 id의 생성 항목 위에 덧씌운다. 생성 파일에 없는 id는 멈춘다.

    생성 항목에 공식 번역(문자열)이 있으면 큐레이션은 물러난다(공식 번역이 나중에 생긴 이름). 예외는 공식 표기를
    일부러 덮어쓴 항목(`metadata.override.<lang>`)뿐이다. 물러나는 목록은 `superseded_curations`로 본다.
    """
    by_id = {x["id"]: x for x in base}
    for c in curation:
        if c["id"] not in by_id:
            raise ValueError(f"생성 파일에 없는 고유명사 id: {c['id']} ({c['source_text']})")
        for lang, val in c["translations"].items():
            if lang == "en" or _confirmed_value(val) is None:
                continue
            target = by_id[c["id"]]
            official = target["translations"].get(lang)
            if isinstance(official, str) and official and not _is_override(c, lang):
                continue
            by_id[c["id"]] = {**target, "translations": {**target["translations"], lang: val}}
    return list(by_id.values())


def _load_json(file_path: Path):
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def load_preprocess_config(
    data_dir: Path,
    generated_dir: Path,
    non_translatables_file: str = "non_translatables_terms.json",
    proper_nouns_file: str = "card_pairs/proper_nouns_final.json",
    proper_noun_curation_file: str = "proper_nouns.json",
    traits_file: str = "traits.json",
    ability_keywords_file: str = "ability_keywords.json",
    keyword_forms_file: str = "keyword_forms.json",
    extra_traits_files: tuple[str, ...] | list[str] = (),
    proper_noun_scope: tuple[str, ...] | list[str] = (),
) -> PreprocessConfig:
    """전처리 설정을 한 번 읽는다. 파일이 없으면 `FileNotFoundError`로 멈춘다.

    Args:
        data_dir: 저장소 `data/`(사람이 정한 것: 아이콘 목록, 특성 큐레이션 파일)
        generated_dir: `$DATA/generated/`(스크립트가 만든 것: 고유명사)
        non_translatables_file: 아이콘과 정규식(`data_dir` 기준)
        proper_nouns_file: 고유명사(`generated_dir` 기준, `games/ahlcg/scripts/build_card_pairs.py`가 만든다)
        proper_noun_curation_file: 공식 번역이 없는 고유명사의 큐레이션 파일(`data_dir` 기준,
            `games/ahlcg/scripts/propose_proper_noun_translations.py`). 확정값만 생성 파일 위에 덧씌운다
        traits_file: 특성 큐레이션 파일(`data_dir` 기준)
        ability_keywords_file: 능력 키워드 큐레이션 파일(`data_dir` 기준)
        keyword_forms_file: 능력 키워드 형태 사양(`data_dir` 기준)
        extra_traits_files: 공식 목록에 없는 특성 파일(`data_dir` 기준, 예: 팬메이드 프로젝트 하나의 특성).
            공식 특성과 겹치면 멈춘다(공식 번역을 덮지 않는다)
        proper_noun_scope: 고유명사 번역을 나누는 항목 메타데이터 키(좁은 범위부터, `PreprocessConfig.for_scope`)

    Returns:
        언어 무관 PreprocessConfig. 대상 언어는 쓰는 쪽에서 정한다.
    """
    non_translatables = _load_json(data_dir / non_translatables_file)
    curation_path = data_dir / proper_noun_curation_file  # 후보 생성 전(처음부터 만들 때)에는 없다
    proper_nouns = _overlay_confirmed(
        _load_json(generated_dir / proper_nouns_file),
        _load_json(curation_path) if curation_path.exists() else [],
    )
    keywords: list[dict] = _load_json(data_dir / traits_file)
    official = {k["source_text"].lower() for k in keywords}
    for extra_file in extra_traits_files:
        extra: list[dict] = _load_json(data_dir / extra_file)
        clash = sorted(k["source_text"] for k in extra if k["source_text"].lower() in official)
        if clash:
            raise ValueError(f"{extra_file}: 공식 특성과 겹친다: {clash}")
        keywords = [*keywords, *extra]
    ability_keywords: list[dict] = _load_json(data_dir / ability_keywords_file)
    keyword_forms: dict = _load_json(data_dir / keyword_forms_file)

    icon_regex = non_translatables.get("regex_patterns", {}).get("icon_pattern", "")

    # Stable placeholder mapping
    icons_list = non_translatables.get("icons", [])
    icon_placeholder_map: dict[str, str] = {}
    placeholder_icon_map: dict[str, str] = {}
    for idx, icon in enumerate(icons_list):
        placeholder = f"[ICON_{idx}]"
        icon_placeholder_map[icon] = placeholder
        placeholder_icon_map[placeholder] = icon

    return PreprocessConfig(
        icon_pattern_str=icon_regex,  # Store pattern string
        icon_placeholder_map=icon_placeholder_map,
        placeholder_icon_map=placeholder_icon_map,
        proper_nouns=proper_nouns,
        keywords=keywords,
        ability_keywords=ability_keywords,
        keyword_forms=keyword_forms,
        proper_noun_scope=tuple(proper_noun_scope),
    )


def preserve_icons(text: str, config: PreprocessConfig) -> tuple[str, dict[str, str]]:
    """Replace icons with placeholders and return mapping.

    Args:
        text: Input text with icons
        config: Preprocessing configuration

    Returns:
        Tuple of (modified_text, icon_map)
    """
    used: set[str] = set()

    def repl(match):
        token = match.group(0)
        placeholder = config.icon_placeholder_map.get(token)
        if placeholder:
            used.add(placeholder)
            return placeholder
        return token

    modified = config.icon_pattern.sub(repl, text)
    icon_map = {ph: config.placeholder_icon_map[ph] for ph in used}
    return modified, icon_map


_WORD_RX = re.compile(r"[A-Za-z0-9]+")
_IRREGULAR_PLURAL = {
    "children": "child",
    "men": "man",
    "women": "woman",
    "mice": "mouse",
    "feet": "foot",
}
# 고유명사 대치에서 건드리지 않는 자리: [[특성]], 이미 대치한 <<…>>, 굵은 능력 표지(`<b>Haunted</b> -`).
# 능력 표지가 같은 이름의 카드(Haunted)로 대치되면 공식 표지(신들린) 대신 카드 이름이 강제된다(2026-12-07)
_PROTECTED_RX = re.compile(r"\[\[.*?\]\]|<<.*?>>|<b>[^<>]{1,40}</b>(?=\s*[-–—])")
_LITERAL_RX = re.compile(
    r"[^A-Za-z0-9\s'’.,\-]"
)  # !, ?, :, … 같은 부호가 이름의 일부면 글자 그대로 찾는다


def _plural_key(word: str) -> str:
    """고유명사용 어간: 복수형만 단수로 돌린다(Snowball처럼 Mutated·Mutation을 묶지 않는다)."""
    w = word.lower()
    if w in _IRREGULAR_PLURAL:
        return _IRREGULAR_PLURAL[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _surface_tokens(text: str) -> list[tuple[str, int, int]]:
    """`normalize.norm_tokens`와 같은 토큰을 원문 문자 위치와 함께 낸다(소유격 's의 s는 건너뛴다)."""
    out = []
    for m in _WORD_RX.finditer(text):
        tok = m.group(0)
        prev = text[m.start() - 1] if m.start() > 0 else ""
        if tok in ("s", "S") and prev in ("'", "’"):
            nxt = text[m.end()] if m.end() < len(text) else ""
            if not nxt.isalnum():
                continue
        out.append((tok, m.start(), m.end()))
    return out


_ARTICLES = frozenset({"The", "A", "An"})
META_CATEGORIES = frozenset({"encounters", "encounter_sets", "cycles", "packs"})
# 사이클·팩·조우 세트 이름이 그것을 가리킨다는 표지
_META_AFTER_RX = re.compile(
    r"(?:</[ib]>)?\s*(?:encounter sets?|campaign guide|campaign|expansion|scenario|cycle)\b", re.I
)
_TITLE_FUNC = frozenset(
    {
        "of",
        "the",
        "a",
        "an",
        "in",
        "and",
        "to",
        "for",
        "at",
        "on",
        "from",
        "with",
        "by",
        "or",
        "is",
        "are",
        "be",
    }
)
_SPAN_RX = re.compile(
    r"“([^“”\n]{1,80})”|\"([^\"\n]{1,80})\"|<i>([^<>\n]{1,80})</i>|<b>([^<>\n]{1,80})</b>"
)


def _is_title(words: list[str]) -> bool:
    """짧은 제목구: 8낱말 이하, 기능어 말고는 모두 대문자·숫자로 시작한다(문장·나열이 아니다)."""
    if not 1 <= len(words) <= 8:
        return False
    return all(w[0].isupper() or w[0].isdigit() or w.lower() in _TITLE_FUNC for w in words) and any(
        w[0].isupper() for w in words
    )


def title_spans(text: str) -> list[tuple[int, int]]:
    """원문이 제목·기록 항목으로 감싼 구간(문자 위치). 따옴표·<i>·<b> 안, 그리고 그 자체가 제목인 줄.
    콜론으로 나뉘면(`Scenario I: Spreading Flames`) 조각마다 본다. 끝 쉼표·마침표와 감싼 괄호는 뺀다."""
    pieces: list[tuple[int, int]] = []
    for m in _SPAN_RX.finditer(text):
        g = next(i for i in range(1, 5) if m.group(i) is not None)
        pieces.append((m.start(g), m.end(g)))
    pos = 0
    for line in text.split(
        "\n"
    ):  # 제목 줄: 마침표로 끝나지 않는 짧은 줄(Scenario I: Spreading Flames)
        if (
            "<" not in line
            and '"' not in line
            and "“" not in line
            and not line.rstrip().endswith(".")
        ):
            pieces.append((pos, pos + len(line)))
        pos += len(line) + 1
    out = []
    for a, b in pieces:
        for part in [*re.finditer(r"[^:]+", text[a:b])]:
            pa, pb = a + part.start(), a + part.end()
            while pa < pb and text[pa] in " (":
                pa += 1
            while pb > pa and text[pb - 1] in " ,.!?)":
                pb -= 1
            words = text[pa:pb].split()
            if pb > pa and not re.search(r"[.!?;,]", text[pa:pb]) and _is_title(words):
                out.append((pa, pb))
    return out


@dataclass(frozen=True, slots=True)
class _ProperNounMatcher:
    index: dict[
        tuple[str, ...], tuple[int, tuple[bool, ...]]
    ]  # 어간 열 → (항목 번호, 단어별 대문자 여부)
    targets: tuple[str, ...]
    max_len: int
    literal: tuple[tuple[str, int], ...]  # 글자 그대로 찾는 (원문, 항목 번호), 긴 것부터


_ICON_TOKEN_RX = re.compile(r"\s*\[[a-z_]+\]")


def _strip_icon_tokens(name: str) -> str:
    return _ICON_TOKEN_RX.sub("", name).strip()


@lru_cache(maxsize=32)  # 범위마다 사전이 조금씩 다르다(`for_scope`)
def _build_matcher(pairs: tuple[tuple[str, str], ...]) -> _ProperNounMatcher:
    """(영어, 번역) 목록으로 복수형을 푼 단어 열 색인을 만든다.

    번역이 원문과 같은(번역되지 않은) 항목은 뺀다. 이름에 !·? 같은 부호가 있는 항목은 `literal`로 글자 그대로 찾는다.
    같은 키에 표기가 여러 개면(Tekeli-Li, Tekeli-li) 대문자 조건은 덜 엄격한 쪽을 쓰고, 번역은 긴 원문 쪽을 쓴다.
    """
    index: dict[tuple[str, ...], tuple[int, tuple[bool, ...]]] = {}
    literal: list[tuple[str, int]] = []
    max_len = 1
    for n, (src, tgt) in enumerate(pairs):
        if tgt.strip() == src.strip():
            continue
        if _LITERAL_RX.search(src):
            literal.append((src, n))
            continue
        # 대치에는 원래 표기와 괄호를 뺀 표기만 쓴다. 쉼표·빗금 조각(검색용 변형)을 넣으면 조각 낱말이 이름 전체의
        # 번역으로 바뀐다(`The Boundary, Broken`의 Broken → 破れた、境界, `Masks, Masks, Masks`의 Mask, 2026-12-07)
        for v in dict.fromkeys((src, re.sub(r"\s*\([^)]*\)", "", src).strip())):
            toks = [t for t, _, _ in _surface_tokens(v)]
            if not toks:
                continue
            caps = tuple(t[0].isupper() for t in toks)
            # "survived the Dunwich Legacy"도 The Dunwich Legacy로. 두 낱말 이름(The Crater)은 흔한 "the crater"와
            # 갈리지 않아 세 낱말 이상만(2026-12-07 실험: the Crater of Unbinding → 크레이터)
            if len(toks) > 2 and toks[0] in _ARTICLES:
                caps = (False, *caps[1:])
            key = tuple(_plural_key(t) for t in toks)
            if key in index:
                m, old_caps = index[key]
                keep = m if len(pairs[m][0]) >= len(src) else n
                index[key] = (keep, tuple(x and y for x, y in zip(old_caps, caps, strict=True)))
            else:
                index[key] = (n, caps)
            max_len = max(max_len, len(toks))
    return _ProperNounMatcher(
        index=index,
        targets=tuple(t for _, t in pairs),
        max_len=max_len,
        literal=tuple(sorted(literal, key=lambda x: -len(x[0]))),
    )


def tag_proper_nouns(
    text: str, config: PreprocessConfig, lang_tgt: str, extra: Mapping[str, str] | None = None
) -> str:
    """고유명사를 `<<번역>>`으로 바꾼다.

    복수형을 단수로 돌린 단어 열로 찾아 단수·복수·소유격이 모두 걸린다.
    긴 이름부터 겹치지 않게 한 번에 바꾼다. 표제어에서 대문자인 단어는 원문에서도 대문자여야 한다
    (특성 이름 "Dreams"가 일반 낱말 "dream"에 걸리지 않게). 소유격 's는 표지 밖에 남긴다: `<<크툴루>>'s`.
    `extra`: 확정 사전 밖의 이름(같은 문서에서 먼저 번역한 카드 이름). 확정 사전에 있는 원문은 덮지 않는다.
    거르는 규칙(2026-12-07 실험 `experiments/proper_noun_tagging/`):
    - 사이클·팩·조우 세트 이름은 제목 구간 전체이거나 뒤에 encounter set·campaign 등이 올 때만 바꾼다("Cultists Alive"는 두기).
    - 따옴표·<i>·<b>·제목 줄의 짧은 제목구 안에서는 구간 전체가 맞을 때만 바꾼다("The Dream-Quest"의 Dream은 두기).
    - 길이가 같으면 카드 이름을 먼저 고른다.
    """
    # 아이콘이 붙은 이름(`Crustacean Hybrid [day]`, `The Syndicate [rogue]`)은 본문에서 아이콘 없이 불린다. 번역에
    # 아이콘이 남으면 본문에 `[day]`가 끼어든다(2026-12-08: 甲殻類・ハイブリッド [day]は…)
    mapping = {
        _strip_icon_tokens(k): _strip_icon_tokens(v)
        for k, v in {**(extra or {}), **config.get_proper_noun_mapping(lang_tgt)}.items()
    }
    mapping.pop("", None)
    if not mapping:
        return text
    category = {
        _strip_icon_tokens(k["source_text"]): (k.get("metadata") or {}).get("category")
        for k in config.proper_nouns
    }
    pairs = tuple(sorted(mapping.items()))
    matcher = _build_matcher(pairs)
    protected = [
        (m.start(), m.end()) for m in _PROTECTED_RX.finditer(text)
    ]  # [[특성]]과 이미 대치한 <<능력 키워드>>는 건드리지 않는다
    toks = [t for t in _surface_tokens(text) if not any(a <= t[1] < b for a, b in protected)]
    key = tuple(_plural_key(t) for t, _, _ in toks)
    # 후보: (우선순위, 단어 수, 카드 이름 아님, 시작 문자, 끝 문자, 항목 번호)
    cands: list[tuple[int, int, int, int, int, int]] = []
    for src, n in matcher.literal:
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(src), text):
            if not any(a <= m.start() < b for a, b in protected):
                cands.append((0, len(src.split()), 0, m.start(), m.end(), n))
    for i in range(len(toks)):
        for length in range(min(matcher.max_len, len(toks) - i), 0, -1):
            hit = matcher.index.get(key[i : i + length])
            if hit is None:
                continue
            n, caps = hit
            surface = toks[i : i + length]
            if all(t[0].isupper() or not c for (t, _, _), c in zip(surface, caps, strict=True)):
                # 소문자 관사로 맞춘 이름(the Clover Club)은 한 낱말 짧게 친다(Clover Club Lounge가 이긴다)
                eff = length - (1 if length > 1 and surface[0][0] in ("the", "a", "an") else 0)
                cands.append(
                    (1, eff, 0, surface[0][1], surface[-1][2], n)
                )  # 짧은 후보도 남긴다(긴 후보가 걸러지면 쓴다)
    spans = title_spans(text)

    def keep(c: tuple[int, int, int, int, int, int]) -> bool:
        start, end, n = c[3:]
        # 표기 변형(Tekeli-Li/Tekeli-li)은 같은 항목으로 묶이므로 원문에 쓰인 표기의 종류를 먼저 본다
        cat = category.get(text[start:end]) or category.get(
            pairs[n][0], "card_name" if pairs[n][0] in (extra or {}) else None
        )
        whole = (start, end) in spans
        if not whole and any(a <= start and end <= b and (a, b) != (start, end) for a, b in spans):
            return False
        return cat not in META_CATEGORIES or whole or bool(_META_AFTER_RX.match(text, end))

    # 길이가 같으면 카드 이름 먼저(The Watcher's Grasp: 카드 Watcher's Grasp > 세트 The Watcher)
    cands = [
        (p, ln, 0 if category.get(pairs[n][0], "card_name") == "card_name" else 1, s0, e0, n)
        for p, ln, _, s0, e0, n in cands
        if keep((p, ln, 0, s0, e0, n))
    ]
    cands.sort(key=lambda c: (c[0], -c[1], c[2], c[3]))
    chosen: list[tuple[int, int, str]] = []
    for _, _, _, start, end, n in cands:
        if all(end <= a or start >= b for a, b, _ in chosen):
            chosen.append((start, end, matcher.targets[n]))
    out, pos = [], 0
    for start, end, target in sorted(chosen):
        out += [text[pos:start], f"<<{target}>>"]
        pos = end
    out.append(text[pos:])
    return "".join(out)


_KW_NUM = r"(?:\d+|X)(?:\s*\[ICON_\d+\])?"  # 숫자, X, 뒤에 붙는 [per_investigator] 같은 아이콘


def _kw_alt(keywords) -> str:
    return "|".join(re.escape(k) for k in sorted(keywords, key=len, reverse=True))


def replace_ability_keywords(text: str, config: PreprocessConfig, lang_tgt: str) -> str:
    """능력 키워드를 `<<번역>>`으로 바꾼다. 확정된 키워드만 바꾼다.

    - 줄 첫머리(따옴표 뒤 포함)에 이어지는 키워드 문장 `Kw.`를 모두 바꾼다. 키워드가 아닌 문장에서 멈춘다.
      형태별(사양은 `keyword_forms.json`의 대상 언어 값): plain `<<번역>>`, number `Concealed 2` → `<<은신 2>>`(`number_forms` 틀),
      paren `Bonded (X)` → `<<결속>>(X)`(괄호 안은 번역 모델이 맡는다),
      uses `Uses (3 charges)` → `<<사용(충전 3회)>>`(`uses_units`, 단위가 없으면 `<<사용>>(3 …)`).
    - 본문 속: 숫자형 키워드+숫자(`Victory X`)는 어디서나, plain 키워드는 `the Kw keyword`와 `<b>Kw</b>`에서만 바꾼다.
      흔한 낱말(Fast, Hidden…)과 카드 이름(Security Patrol)을 건드리지 않으려고 문맥을 좁혔다.
    """
    mapping = config.get_ability_keyword_mapping(lang_tgt)
    if not mapping:
        return text
    # 형태 사양은 언어별이다. 키워드가 있는데 그 언어 사양이 없으면 멈춘다(다른 언어 단위가 섞이지 않게).
    units = config.keyword_forms["uses_units"].get(lang_tgt)
    number_forms = config.keyword_forms["number_forms"].get(lang_tgt)
    if units is None or number_forms is None:
        raise KeyError(
            f"keyword_forms.json에 {lang_tgt} 형태 사양(uses_units, number_forms)이 없다"
        )
    by_form: dict[str, list[str]] = {}
    for src, (_, form) in mapping.items():
        by_form.setdefault(form, []).append(src)

    def number(src: str, n: str) -> str:
        return number_forms.get(src, number_forms["_default"]).format(kw=mapping[src][0], n=n)

    def uses(n: str, unit: str) -> str:
        tgt = mapping["Uses"][0]
        form = units.get(unit) or units.get(unit.lower())
        if form is None:
            return f"<<{tgt}>>({n} {unit})"
        return f"<<{tgt}({form.replace('N', n)})>>"

    alt = _kw_alt(mapping)
    sentence = re.compile(
        rf"(?P<kw>{alt})(?:\s*\((?P<paren>[^()]*)\)|\s+(?P<num>{_KW_NUM}))?\.(?=\s|$|<|[\"”])"
    )

    def one(m: re.Match) -> str | None:
        src, paren, num = m.group("kw"), m.group("paren"), m.group("num")
        tgt, form = mapping[src]
        if form == "plain" and paren is None and num is None:
            return f"<<{tgt}>>."
        if form == "number" and num is not None:
            return f"<<{number(src, num)}>>."
        if form == "paren" and paren is not None:
            return f"<<{tgt}>>({paren})."
        if form == "uses" and paren is not None:
            um = re.fullmatch(rf"({_KW_NUM})\s+(.+)", paren.strip())
            return (uses(um.group(1), um.group(2)) if um else f"<<{tgt}>>({paren})") + "."
        return None

    def run(text: str, pos: int) -> tuple[str, int]:
        """`pos`부터 이어지는 키워드 문장을 바꾼다. (바꾼 문자열, 끝 위치)."""
        out = []
        while m := sentence.match(text, pos):
            rep = one(m)
            if rep is None:
                break
            gap = re.match(r"\s*", text[m.end() :]).end()
            out += [rep, text[m.end() : m.end() + gap]]
            pos = m.end() + gap
        return "".join(out), pos

    # 키워드 줄이 시작하는 곳: 줄 첫머리, 그리고 `gains: "Hunter. …"`처럼 콜론 뒤 따옴표 안
    starts = re.compile(r"^[ \t]*[\"“]?|:\s*[\"“]", re.MULTILINE)
    out, pos = [], 0
    for st in starts.finditer(text):
        if st.end() < pos:
            continue
        rep, end = run(text, st.end())
        out += [text[pos : st.end()], rep]
        pos = max(end, st.end())
    out.append(text[pos:])
    text = "".join(out)
    if num_kws := by_form.get("number"):
        text = re.sub(
            rf"(?<![<A-Za-z])({_kw_alt(num_kws)})\s+({_KW_NUM})(?![A-Za-z0-9])",
            lambda m: f"<<{number(m.group(1), m.group(2))}>>",
            text,
        )
    if plain := by_form.get("plain"):
        plain_alt = _kw_alt(plain)
        text = re.sub(
            rf"(?<=\bthe )({plain_alt})(?= keywords?\b)",
            lambda m: f"<<{mapping[m.group(1)][0]}>>",
            text,
        )
        text = re.sub(
            rf"<b>({plain_alt})</b>", lambda m: f"<b><<{mapping[m.group(1)][0]}>></b>", text
        )
    return text


def replace_keywords(text: str, config: PreprocessConfig, lang_tgt: str) -> str:
    """Replace keywords in brackets/italics with target language equivalents.

    Args:
        text: Input text
        config: Preprocessing configuration
        lang_tgt: Target language code (e.g., "ko", "es")

    Returns:
        Text with keywords replaced in target language
    """
    mapping = config.get_keyword_mapping(lang_tgt)

    pattern_brackets = r"\[\[(.*?)\]\]"
    pattern_asterisk = r"_\*(.*?)\*_"
    pattern_italic = r"_(.*?)_"

    lower = {k.lower(): v for k, v in mapping.items()}

    def repl_brackets(m):
        en = m.group(1)
        target = mapping.get(en) or lower.get(en.lower())  # [[cultist]]처럼 소문자로 쓴 표기도 있다
        return f"[[{target}]]" if target else m.group(0)

    def repl_ast(m):
        en = m.group(1)
        target = mapping.get(en)
        return f"_*{target}*_" if target else m.group(0)

    def repl_italic(m):
        en = m.group(1)
        target = mapping.get(en)
        return f"_{target}_" if target else m.group(0)

    text = re.sub(pattern_brackets, repl_brackets, text)
    text = re.sub(pattern_asterisk, repl_ast, text)
    text = re.sub(pattern_italic, repl_italic, text)
    return text


class UnknownTraitError(ValueError):
    """특성 칸에 특성 목록(`games/<game>/data/traits.json`)에 없는 특성이 있다. 카드 데이터를 다시 만들어야 한다."""


def translate_traits_line(text: str, config: PreprocessConfig, lang_tgt: str) -> str | None:
    """카드 특성 칸(`Item. Tool.`)을 확정 특성 번역으로 바로 옮긴다(`물품. 도구.`).

    확정 전 특성이 있으면 None(번역 모델에 맡긴다). 이미 모두 대상 언어 확정 특성이면(공식 번역이 들어간
    카드 파일) 그대로 둔다. 목록에 없는 특성이 있으면 `UnknownTraitError`로 멈춘다.
    """
    known = {k["source_text"] for k in config.keywords}
    traits = [t.strip() for t in text.split(".") if t.strip()]
    mapping = config.get_keyword_mapping(lang_tgt)
    if traits and all(t in set(mapping.values()) for t in traits):
        return text
    if unknown := [t for t in traits if t not in known]:
        raise UnknownTraitError(
            f"특성 목록에 없는 특성: {unknown} ({text!r}). games/ahlcg/scripts/build_card_pairs.py --update-curation으로 "
            "카드 데이터와 games/<game>/data/traits.json을 다시 만들고 큐레이션한다"
        )
    if not traits or any(t not in mapping for t in traits):
        return None
    return " ".join(f"{mapping[t]}." for t in traits)


# 카드 이름을 감싸지 않는 자리(공식 번역 관례, 2026-12-05 카드 문장 TM 3,903행 조사: 태그된 카드 이름 89%가 ‘ ’):
# 덱 구성 요구조건·시작 플레이 영역 같은 목록 줄, 능력 키워드 괄호 안(결속(X)), 'X deck'·'X Nights'.
# 원문이 큰따옴표로 감싼 카드 이름(act 2a - "The Sheldon Gang")도 공식은 ‘ ’다(주요목적·주요사건 참조 26:3)
_LIST_LINE_RX = re.compile(
    r"Deckbuilding (Requirements|Options|Restrictions)|Starting play area|Additional requirements",
    re.I,
)
_TAG_RX = re.compile(r"<<([^<>]+)>>")
_NO_QUOTE_AFTER_RX = re.compile(r"\s*(deck|Nights)\b")


def card_name_quotes(
    processed: str, card_targets: frozenset[str]
) -> list[dict[str, tuple[str, str]]]:
    """전처리한 원문의 줄마다 감쌀 카드 이름 표지를 정한다. 줄마다 {번역: (여는 부호, 닫는 부호)}.

    목록 줄(덱 구성 요구조건 등)은 빈 사전이다. 이름이 대사(!·?로 끝남)면 “ ”.
    """
    lines: list[dict[str, tuple[str, str]]] = []
    for line in processed.split("\n"):
        out: dict[str, tuple[str, str]] = {}
        lines.append(out)
        if _LIST_LINE_RX.search(line):
            continue
        for m in _TAG_RX.finditer(line):
            target = m.group(1)
            if target not in card_targets:
                continue
            before, after = line[: m.start()], line[m.end() :]
            if before.endswith(">>(") or _NO_QUOTE_AFTER_RX.match(after):
                continue
            out[target] = ("“", "”") if target.rstrip().endswith(("!", "?")) else ("‘", "’")
    return lines


def quote_card_names(text: str, line_quotes: list[dict[str, tuple[str, str]]]) -> str:
    """줄마다 `quote_line`을 적용한다. 번역문 줄 수가 원문과 다르면 모든 줄의 이름을 합쳐 전체에 적용한다
    (그때는 같은 이름이 목록 줄과 다른 줄에 함께 나오면 목록 줄 쪽도 감싸진다)."""
    lines = text.split("\n")
    if len(lines) == len(line_quotes):
        return "\n".join(quote_line(t, q) for t, q in zip(lines, line_quotes, strict=True))
    merged = {k: v for q in line_quotes for k, v in q.items()}
    return quote_line(text, merged)


def quote_line(text: str, quotes: Mapping[str, tuple[str, str]]) -> str:
    """번역문에서 카드 이름 번역을 따옴표로 감싼다. 이미 따옴표(‘ ' “ ")가 붙은 자리, 한글·영숫자에 이어진 자리
    (더 긴 낱말의 일부), 이미 감싼 더 긴 이름 안은 건드리지 않는다. 다른 따옴표(' " “ ”)로 감싼 이름은 정해진 부호로 바꾼다."""
    taken: list[tuple[int, int]] = []
    edits: list[tuple[int, int, str]] = []
    for target in sorted(quotes, key=len, reverse=True):
        open_q, close_q = quotes[target]
        for m in re.finditer(re.escape(target), text):
            a, b = m.start(), m.end()
            if any(x < b and a < y for x, y in taken):
                continue
            prev = text[a - 1] if a else ""
            if prev and (prev.isalnum() or "가" <= prev <= "힣"):
                continue
            taken.append((a, b))
            if (prev, text[b : b + 1]) in (("'", "'"), ('"', '"'), ("“", "”")):
                edits.append((a - 1, b + 1, f"{open_q}{target}{close_q}"))
            elif prev and prev in "‘“\"'":
                continue
            else:
                edits.append((a, b, f"{open_q}{target}{close_q}"))
    for a, b, rep in sorted(edits, reverse=True):
        text = text[:a] + rep + text[b:]
    return text


# --- 원문 병기(일본어) ---
# 일본어 카드 번역은 대치한 이름·특성·키워드 뒤에 영어 원문을 붙인다: `協力者<Ally>属性`, `セス・ビショップ<Seth Bishop>`.
# 팬 번역 PDF(BGG kotsume) 관례이고 규칙 본문에만 붙인다(플레이버·이름·특성 칸에는 없다, 2026-12-07 조사).
# 번역 모델에 맡기지 않고 후처리가 붙인다. 숫자·단위가 붙는 키워드(勝利ポイント 1 点, 使用(チャージ 3))에는 붙이지 않는다.
SOURCE_ANNOTATION_LANGS = frozenset({"ja"})
_TAGGED_RX = re.compile(r"(<<([^<>]+)>>|\[\[([^\[\]]+)\]\])(?!<)")
# 병기 `<Ally>`와 HTML 표시(`<b>`, `</i>`)를 가른다
_SOURCE_NOTE_RX = re.compile(
    r"(?<!<)<(?!/?(?:b|i|u|em|strong|cite|br|p|span|sup|sub|center|hr|ul|ol|li|blockquote)\b)[A-Za-z][^<>]*>"
)


def source_annotations(
    source: str,
    config: PreprocessConfig,
    lang_tgt: str,
    extra_names: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """번역문에서 찾을 글자 → 붙일 영어. 원문에 나온 것만.

    - 고유명사·문서 안 카드 이름: 대소문자까지 같은 낱말(카드 이름 "Game"이 "per game"에 걸리지 않게)
    - 특성: 원문에 `[[Trait]]` 표기가 있을 때만, 번역문의 `[[번역]]`을 찾는다(키가 `[[번역]]`)
    - 능력 키워드(plain): 본문 속 언급(`the retaliate keyword`, `<b>Hunter</b>`)이 있을 때만. 팬 번역은 키워드 줄
      (`Hunter.` → `ハンター。`)에는 붙이지 않고 본문 속 언급에만 붙인다(`報復<retaliate>のキーワード`)
    """
    out: dict[str, str] = {}

    def add(key: str, en: str) -> None:
        out.setdefault(key, en)

    for mapping in (config.get_proper_noun_mapping(lang_tgt), dict(extra_names or {})):
        for en, tgt in mapping.items():
            if en in source and re.search(rf"(?<![A-Za-z]){re.escape(en)}(?![A-Za-z])", source):
                add(tgt, en)
    for en, tgt in config.get_keyword_mapping(lang_tgt).items():
        if hit := re.search(rf"\[\[({re.escape(en)})\]\]", source, re.I):
            add(f"[[{tgt}]]", hit.group(1))
    for en, (tgt, form) in config.get_ability_keyword_mapping(lang_tgt).items():
        if form != "plain":
            continue
        if hit := re.search(
            rf"\bthe ({re.escape(en)}) keywords?\b|<b>({re.escape(en)})</b>", source, re.I
        ):
            add(tgt, hit.group(1) or hit.group(2))
    return out


def replaced_annotations(processed: str, candidates: Mapping[str, str]) -> dict[str, str]:
    """후보 중 전처리가 실제로 대치한 것만: 전처리한 원문에 표지(`<<번역>>`, `[[번역]]`)로 남은 것.

    대치는 정해진 순서(능력 키워드 → 고유명사 → 특성)로 앞에서 바꾼 자리를 보호하며 하므로, 표지가 곧 대치 결과다.
    원문에서 다시 찾은 후보만 쓰면 일반 낱말("per game")까지 걸린다."""
    tagged = {f"<<{t}>>" for t in _TAG_RX.findall(processed)} | set(
        re.findall(r"\[\[[^\[\]]+\]\]", processed)
    )
    return {
        k: v for k, v in candidates.items() if (k if k.startswith("[[") else f"<<{k}>>") in tagged
    }


def annotate_sources(text: str, annotations: Mapping[str, str]) -> str:
    """번역문에서 `source_annotations`의 글자가 처음 나오는 곳 뒤에 `<영어>`를 붙인다(팬 번역도 대개 처음에만 붙인다).

    번역 모델이 `<<…>>` 표지를 지우기도 해서 표지가 아니라 글자로 찾는다(표지를 지운 뒤에 부른다). 긴 것부터 찾고,
    이미 붙은 곳·다른 것 안은 건드리지 않는다. 한 글자는 찾지 않는다(낱말 경계가 없는 일본어에서 다른 낱말 일부에
    걸리지 않게, 특성은 `[[ ]]`까지 키라 해당 없다)."""
    taken: list[tuple[int, int]] = []
    edits: list[tuple[int, str]] = []
    for key in sorted(annotations, key=len, reverse=True):
        if len(key) < 2:
            continue
        for m in re.finditer(re.escape(key), text):
            a, b = m.start(), m.end()
            if any(x < b and a < y for x, y in taken):
                continue
            taken.append((a, b))
            if text[b : b + 1] != "<":
                edits.append((b, f"<{annotations[key]}>"))
            break
    for pos, ins in sorted(edits, reverse=True):
        text = text[:pos] + ins + text[pos:]
    return text


def strip_source_annotations(text: str) -> str:
    """`協力者<Ally>属性` → `協力者属性`. TM 예문을 프롬프트에 넣을 때 쓴다(모델이 병기를 따라 써 두 번 붙지 않게)."""
    return _SOURCE_NOTE_RX.sub("", text)


def preprocess_text(
    text: str, config: PreprocessConfig, lang_tgt: str, extra_names: Mapping[str, str] | None = None
) -> PreprocessResult:
    """Full preprocessing pipeline: icons → ability keywords → proper nouns → traits.

    능력 키워드를 고유명사보다 먼저 바꾼다(`Relentless.` 같은 키워드 줄이 같은 이름의 카드로 걸리지 않게).

    Args:
        text: Input text to preprocess
        config: Preprocessing configuration
        lang_tgt: Target language code (e.g., "ko", "es")

    Returns:
        PreprocessResult with processed text and icon mappings
    """
    preserved, icon_map = preserve_icons(text, config)
    preserved = replace_ability_keywords(preserved, config, lang_tgt)
    preserved = tag_proper_nouns(preserved, config, lang_tgt, extra_names)
    card_targets = config.get_card_name_targets(lang_tgt) | frozenset((extra_names or {}).values())
    quotes = card_name_quotes(preserved, card_targets)
    preserved = replace_keywords(preserved, config, lang_tgt)
    annotations = (
        replaced_annotations(preserved, source_annotations(text, config, lang_tgt, extra_names))
        if lang_tgt in SOURCE_ANNOTATION_LANGS
        else {}
    )
    return PreprocessResult(
        processed_text=preserved, icon_map=icon_map, card_quotes=quotes, annotations=annotations
    )


# 블록 태그와 그 둘레 공백. 모델에는 보이지 않고, 사이의 글 조각만 목록으로 번역해 다시 끼운다(위치·순서·개수 고정)
_BLOCK_SEP_RE = re.compile(r"((?:\s*(?:</?blockquote>|<hr\s*/?>)\s*)+)", re.IGNORECASE)


def split_blocks(text: str) -> list[str]:
    """`<blockquote>`·`<hr>` 경계로 나눈다. 짝수 자리는 글 조각, 홀수 자리는 블록 태그(둘레 공백 포함)."""
    return _BLOCK_SEP_RE.split(text)


def block_segments(parts: list[str]) -> list[str]:
    """번역할 조각(빈 조각 제외)."""
    return [p for p in parts[::2] if p.strip()]


def join_blocks(parts: list[str], translated: list[str]) -> str:
    """`split_blocks` 조각 자리에 번역을 차례로 넣는다."""
    it = iter(translated)
    return "".join(next(it) if i % 2 == 0 and p.strip() else p for i, p in enumerate(parts))


def restore_icons(text: str, icon_map: dict[str, str], config: PreprocessConfig) -> str:
    """Restore icons from placeholders.

    Args:
        text: Text with icon placeholders
        icon_map: Mapping of placeholders to icons
        config: Preprocessing configuration (for fallback)

    Returns:
        Text with icons restored
    """
    pattern = re.compile(r"[<\[]ICON_(\d+)[>\]]")

    def repl(match):
        idx = match.group(1)
        placeholder = f"[ICON_{idx}]"
        return icon_map.get(
            placeholder, config.placeholder_icon_map.get(placeholder, match.group(0))
        )

    return pattern.sub(repl, text)


def remove_proper_noun_tags(text: str) -> str:
    """Remove proper noun tags (<< >>, 《 》) from text.

    Args:
        text: Text with proper noun tags

    Returns:
        Text with tags removed
    """
    if text is None:
        return text
    pattern = re.compile(r"[<‹]{2}(.*?)[>›]{2}", re.DOTALL)
    pattern2 = re.compile(r"《(.*?)》", re.DOTALL)
    text = pattern.sub(r"\1", text)
    text = pattern2.sub(r"\1", text)
    return text


# --- 숫자 뒤 조사(한국어) ---
# 모델이 숫자 뒤 조사를 고르지 않고 '(으)로', '을/를'처럼 남길 때가 있다(2026-12-05 본편 번역 34곳, `<b>(→R1)</b>(으)로`).
# 숫자를 한국어로 읽은 끝소리로 고른다: 0 영·10 십·…(받침), 1 일·7 칠·8 팔(ㄹ 받침), 3 삼·6 육(받침), 2 이·4 사·5 오·9 구(받침 없음).
_KO_BATCHIM_DIGITS = "013678"  # 끝자리가 이 숫자면 받침이 있다(0은 영·십·백·천·만 모두 받침)
_KO_RIEUL_DIGITS = "178"  # ㄹ 받침: '(으)로'는 '로'
_KO_PAIRS = {  # 표기 → (받침 있을 때, 받침 없을 때)
    "(으)로": ("으로", "로"),
    "은/는": ("은", "는"), "는/은": ("은", "는"),
    "이/가": ("이", "가"), "가/이": ("이", "가"),
    "을/를": ("을", "를"), "를/을": ("을", "를"),
    "과/와": ("과", "와"), "와/과": ("과", "와"),
}  # fmt: skip
_KO_NUMBER_PARTICLE_RE = re.compile(
    r"(\d|(?<![A-Za-z])X)((?:\)|\]|</[a-z]+>)*)(" + "|".join(re.escape(k) for k in _KO_PAIRS) + ")"
)  # 변수 X('엑스', 받침 없음)도 숫자처럼 고른다


def fix_number_particles_ko(text: str) -> str:
    """숫자나 변수 X(뒤에 닫는 괄호·태그가 붙어도 된다) 바로 뒤에 고르지 않고 남은 조사 표기를 숫자 읽기대로 고른다."""

    def pick(m: re.Match[str]) -> str:
        digit, tail, pair = m.groups()
        with_batchim, without = _KO_PAIRS[pair]
        if pair == "(으)로" and digit in _KO_RIEUL_DIGITS:
            return digit + tail + without
        return digit + tail + (with_batchim if digit in _KO_BATCHIM_DIGITS else without)

    return _KO_NUMBER_PARTICLE_RE.sub(pick, text)


# 대상 언어별 번역 뒤 처리(없으면 하지 않는다)
POSTPROCESS_BY_LANG = {"ko": fix_number_particles_ko}

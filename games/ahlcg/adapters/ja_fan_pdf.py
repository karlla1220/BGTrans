"""일본어 팬 번역 PDF(BGG 업로더 kotsume, `$DATA/external/bgg_ahlcg_ja/`) 읽기.

카드 PDF는 카드 면마다 이런 칸을 가진다(줄 단위, NFKC 정규화 뒤):

    カード番号 1            (범위 `119-120`, 접미사 `1a`도 있다)
    種別 探索者カード
    面 表
    原タイトル * Zoey Samaras / The Chef
    タイトル * ゾーイ・サマラス / シェフ
    本文 ...

- LibreOffice 6.0으로 만든 PDF는 ToUnicode 표가 깨져 있다: 글리프 하나가 뒤따르는 글자열 전체로 대응된다
  (`<1E>` → 君のターンが開始した後で). 대응값의 첫 글자만 맞으므로 첫 글자로 자른다(합자 fi·fl 등은 둔다).
  원본 파일은 고치지 않고 메모리에서만 고친다.
- 아이콘 글꼴(AHLCGSymbol)의 글자는 `{sym:r}`처럼 표시해 둔다. 아이콘 이름으로 바꾸는 것은 짝 짓기 단계가 한다.
- 본문 안 `訳語<English>`는 일본어 쪽 표기 관례라 그대로 둔다.
- 만든 프로그램이 다르면 형식이 다를 수 있다. 깨짐 흔적이 남거나 카드 칸이 하나도 안 잡히면 멈춘다
  (새 형식은 사람이 확인하고 이 파일을 고친다).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf

SYMBOL_FONT = "AHLCGSymbol"
ICON_MARGIN = 30  # 줄 상자 밖으로 이만큼(pt)까지 놓인 그림도 그 줄의 아이콘으로 본다
LIGATURES = {"ff", "fi", "fl", "ffi", "ffl", "ft", "tt", "Th", "st"}
FIELDS = ("種別", "面", "原タイトル", "タイトル", "原本文", "本文")
# 원본에서 칸 이름이 잘리거나 잘못 쓰인 줄(줄 전체가 이것일 때만): 던위치 `タイト`, 심연의 수호자 `カード番号`(本文 자리)
LABEL_ALIASES = {"タイト": "タイトル", "カード番号": "本文"}
# 같은 4글자 이상 덩어리가 바로 되풀이되면 ToUnicode가 아직 깨진 것이다.
GARBLE = re.compile(r"([぀-ヿ一-鿿]{4,})\1")
MAX_GARBLE = 3
PAGE_FOOTER = re.compile(r"^\d+\s*/\s*\d+$")  # 1/25, 6 / 13
CARD_HEADER = re.compile(r"^カード番号\s*:?\s*\d+[a-z]?(?:\s*-\s*\d+[a-z]?)?\s*$")  # 목차·구획 줄
NUMBER_LINE = re.compile(
    r"^(?:カード番号\s*:?\s*)?(?:(\d+[a-z]?(?:\s*-\s*\d+[a-z]?)?)|\(なし\))\s*(\(.*\))?\s*$"
)


@dataclass
class CardFace:
    number: str  # "1", "1a", "119-120", 번호 없는 카드는 "none"
    note: str  # 번호 줄의 덧붙임, 예: "(21 と同じカード)"
    kind: str
    side: str
    title_en: str
    title_ja: str
    body: str


def _first_char(hexs: str) -> str:
    if bytes.fromhex(hexs).decode("utf-16-be", "replace") in LIGATURES:
        return hexs
    n = 8 if 0xD800 <= int(hexs[:4], 16) <= 0xDBFF else 4  # 서로게이트 쌍
    return hexs[:n]


def _fix_cmap(cmap: str) -> tuple[str, int]:
    fixed = 0

    def cut(m: re.Match) -> str:
        nonlocal fixed
        value = _first_char(m.group(2))
        fixed += value != m.group(2)
        return f"{m.group(1)}<{value}>"

    out, section = [], None
    for line in cmap.splitlines():
        s = line.strip()
        if s.endswith("beginbfchar"):
            section = "char"
        elif s.endswith("beginbfrange"):
            section = "range"
        elif s.startswith("end"):
            section = None
        elif section == "char":
            line = re.sub(r"^(\s*<[0-9A-Fa-f]+>\s*)<([0-9A-Fa-f]+)>", cut, line)
        elif section == "range" and "[" not in line:
            line = re.sub(r"^(\s*<[0-9A-Fa-f]+>\s*<[0-9A-Fa-f]+>\s*)<([0-9A-Fa-f]+)>", cut, line)
        out.append(line)
    return "\n".join(out), fixed


def fix_tounicode(doc: pymupdf.Document) -> int:
    """깨진 ToUnicode 대응을 메모리에서 고친다. 고친 대응 수를 돌려준다."""
    total, seen = 0, set()
    for xref in range(1, doc.xref_length()):
        kind, value = doc.xref_get_key(xref, "ToUnicode")
        if kind != "xref" or value in seen:
            continue
        seen.add(value)
        sx = int(value.split()[0])
        new, n = _fix_cmap(doc.xref_stream(sx).decode("latin1"))
        if n:
            doc.update_stream(sx, new.encode("latin1"))
            total += n
    return total


def _line_images(page: pymupdf.Page, lines: list[dict]) -> dict[int, list[tuple[float, str]]]:
    """본문 줄 사이에 그림으로 박힌 아이콘(초기 PDF): 줄 번호 → [(x, `{img:지문}`)].
    줄 높이의 2배보다 작은 그림만 본다. 여러 줄에 걸친 그림(시나리오 참조 카드의 카오스 토큰)은 걸친 줄 중 맨 위 줄에
    붙인다(아래 줄에 붙이면 문단을 이을 때 문장 가운데로 들어간다)."""
    out: dict[int, list[tuple[float, str]]] = {}
    for im in page.get_image_info(hashes=True):
        x0, y0, x1, y1 = im["bbox"]
        hits = []
        for k, ln in enumerate(lines):
            lx0, ly0, lx1, ly1 = ln["bbox"]
            if y1 - y0 > 2 * (ly1 - ly0) or not (lx0 - ICON_MARGIN <= x0 <= lx1 + ICON_MARGIN):
                continue
            if min(y1, ly1) - max(y0, ly0) >= 0.3 * min(ly1 - ly0, y1 - y0):
                hits.append((ly0, k))
        if hits:
            out.setdefault(min(hits)[1], []).append((x0, "{img:" + im["digest"].hex()[:8] + "}"))
    return out


def _page_text(page: pymupdf.Page) -> str:
    """페이지 글. 아이콘 글꼴 글자는 `{sym:x}`, 줄 안의 그림 아이콘은 `{img:지문}`으로 제자리에 넣는다."""
    lines = [ln for block in page.get_text("rawdict")["blocks"] for ln in block.get("lines", [])]
    images = _line_images(page, lines)
    out = []
    for k, line in enumerate(lines):
        items: list[tuple[float, str]] = []
        for span in line["spans"]:
            sym = SYMBOL_FONT in span["font"]
            for ch in span["chars"]:
                c = ch["c"]
                if sym:
                    if not c.isspace():
                        items.append((ch["bbox"][0], f"{{sym:{c}}}"))
                else:
                    items.append((ch["bbox"][0], c))
        items += images.get(k, [])
        items.sort(key=lambda t: t[0])  # 정렬은 안정적이라 같은 x의 글자 순서는 그대로다
        out.append("".join(t for _, t in items))
    return "\n".join(out)


def read_pdf(path: Path, data: bytes | None = None) -> tuple[str, dict]:
    """PDF 전체 텍스트(NFKC)와 정보(producer, 고친 대응 수, 깨짐 흔적 수). 깨짐이 남으면 멈춘다.
    `data`를 주면 그 바이트를 읽는다(ZIP 안의 PDF). `path`는 이름 표시에만 쓴다."""
    doc = pymupdf.open(stream=data, filetype="pdf") if data is not None else pymupdf.open(path)
    fixed = fix_tounicode(doc)
    text = unicodedata.normalize("NFKC", "\n\f\n".join(_page_text(p) for p in doc))
    garble = len(GARBLE.findall(text))
    info = {
        "producer": doc.metadata.get("producer"),
        "pages": doc.page_count,
        "fixed_mappings": fixed,
        "garble": garble,
    }
    if garble > MAX_GARBLE:
        raise ValueError(
            f"{path.name}: {garble} garbled runs remain after the ToUnicode fix (new PDF format?) {info}"
        )
    return text, info


def parse_cards(text: str) -> list[CardFace]:
    """카드 면 목록. `種別` 줄 바로 앞의 줄을 카드 번호 줄로 본다.

    번호 줄 변형: `カード番号 1`, `カード番号: 1a`, `カード番号119-120`, `カード番号22(21 と同じカード)`,
    `カード番号(なし)`, 숫자만 `180`. 이 밖의 줄이면 멈춘다(새 형식).
    """
    lines = [ln.strip() for ln in text.replace("\f", "").splitlines()]
    starts = []
    for i, ln in enumerate(lines):
        if not (ln == "種別" or ln.startswith("種別 ")):
            continue
        j = i - 1
        while j >= 0 and not lines[j]:
            j -= 1
        m = NUMBER_LINE.match(lines[j]) if j >= 0 else None
        if not m:
            raise ValueError(f"unknown card number line before 種別: {lines[j]!r}")
        starts.append((j, (m.group(1) or "").replace(" ", "") or "none", m.group(2) or ""))
    faces = []
    for k, (j, number, note) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        faces.append(_parse_face(number, note, lines[j + 1 : end]))
    return faces


def _parse_face(number: str, note: str, lines: list[str]) -> CardFace:
    fields: dict[str, list[str]] = {}
    current = None
    for ln in lines:
        # 칸 이름은 줄 앞에 온다. 내용이 붙어 나오기도 한다(`本文一階.`). 本文이 시작된 뒤에는 칸 이름을 보지 않는다.
        label = LABEL_ALIASES.get(ln) or next((f for f in FIELDS if ln.startswith(f)), None)
        if label and current != "本文" and label not in fields:
            current = label
            rest = "" if ln in LABEL_ALIASES else ln[len(label) :].strip()
            fields.setdefault(label, [])
            if rest:
                fields[label].append(rest)
        elif current:
            fields[current].append(ln)

    def get(name: str, sep: str = "\n") -> str:
        return sep.join(
            x
            for x in fields.get(name, [])
            if x and not PAGE_FOOTER.match(x) and not CARD_HEADER.match(x)
        ).strip()

    body = get("本文").split("\n")
    # 영어 본문을 `本文`으로 잘못 적고 일본어 `本文`이 다시 나오는 원본(카니발 등): 마지막 `本文` 뒤만 쓴다
    again = [i for i, x in enumerate(body) if x == "本文"]
    if again:
        body = body[again[-1] + 1 :]
    return CardFace(
        number=number,
        note=note,
        kind=get("種別", " "),
        side=get("面", " "),
        title_en=get("原タイトル", " / "),
        title_ja=get("タイトル", " / "),
        body="\n".join(x for x in body if x).strip(),
    )


# --- ArkhamDB 카드에 잇기 -------------------------------------------------------------

TITLE_SIM = 0.85  # PDF 영어 제목의 오타(Gryphs, Alter, Sutvivor)를 받아들이는 문자열 유사도
# `面` 표시. 미공개(UNREVEALED, 未解明)를 공개(REVEALED, 解明)보다 먼저 본다(앞부분이 겹친다).
BACK_SIDES = ("裏", "UNREVEALED", "未解明", "ハード", "HARD", "SPECTRAL")
FRONT_SIDES = ("表", "REVEALED", "解明", "イージー", "EASY", "非SPECTRAL")


def norm_title(s: str | None) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower().replace("’", "'").replace("…", "...")
    return re.sub(r"[^a-z0-9]", "", s)


def code_prefix(code: str) -> str:
    """사이클 접두어: 02001 → 02, 05161a → 05."""
    return re.sub(r"[a-z]+$", "", code)[:-3]


def _card_titles(card: dict) -> dict[str, str]:
    """정규화한 제목 → 그 제목이 있는 면(front/back)."""
    out = {}
    if card.get("back_name"):
        out[norm_title(card["back_name"])] = "back"
    if card.get("subname"):
        out[norm_title(card["name"] + card["subname"])] = "front"
    out[norm_title(card["name"])] = "front"
    return out


def _title_side(face: CardFace, card: dict) -> str | None:
    """면 제목이 카드의 어느 면 제목과 맞는지(오타 허용). 안 맞으면 None."""
    from difflib import SequenceMatcher

    parts = face.title_en.split(" / ")
    keys = {norm_title(parts[0]), norm_title("".join(parts[:2]))} - {""}
    best, side = 0.0, None
    for title, s in _card_titles(card).items():
        for k in keys:
            r = 1.0 if k == title else SequenceMatcher(None, k, title).ratio()
            if r > best:
                best, side = r, s
    return side if best >= TITLE_SIM else None


def face_side(face: CardFace, title_side: str) -> str:
    """ArkhamDB 면. ArkhamDB 로케이션은 공개 면이 앞면(text), 미공개 면이 뒷면(back_text)이다.
    `面` 표시가 없으면 제목이 맞은 면을 따른다."""
    side = face.side.upper()
    if side.startswith(BACK_SIDES):
        return "back"
    if side.startswith(FRONT_SIDES):
        return "front"
    return title_side


def cycle_prefix(faces: list[CardFace], cards: list[dict]) -> str | None:
    """PDF의 사이클 접두어: 번호와 제목이 정확히 맞는 카드들의 접두어 투표."""
    by_pos: dict[int, list[dict]] = {}
    for c in cards:
        by_pos.setdefault(c.get("position"), []).append(c)
    votes: dict[str, int] = {}
    for f in faces:
        t = norm_title(f.title_en.split(" / ")[0])
        for n in re.findall(r"\d+", f.number):
            for c in by_pos.get(int(n), []):
                if t and t in _card_titles(c):
                    votes[code_prefix(c["code"])] = votes.get(code_prefix(c["code"]), 0) + 1
    return max(votes, key=votes.get) if votes else None


def _exact_title(face: CardFace, card: dict) -> str | None:
    """면 제목이 부제나 뒷면 이름까지 정확히 맞는 면(front|back). 이름만 같은 카드는 None.
    `Whispers in Your Head (Dismay)`, `Strange Solution / Acidic Ichor`, 뒷면 이름 `Trapped in Time`."""
    parts = face.title_en.split(" / ")
    keys = {norm_title(parts[0]), norm_title("".join(parts[:2]))} - {""}
    name = norm_title(card["name"])
    if card.get("subname") and norm_title(card["name"] + card["subname"]) in keys:
        return "front"
    back = norm_title(card.get("back_name"))
    if back and back != name and back in keys:
        return "back"
    return None


def _has_subtitle(face: CardFace) -> bool:
    parts = face.title_en.split(" / ")
    return len(parts) > 1 or "(" in parts[0]


def match_faces(
    faces: list[CardFace], cards: list[dict]
) -> tuple[list[tuple[CardFace, dict, str]], list[CardFace]]:
    """면마다 (면, ArkhamDB 카드, front|back). 1) 같은 사이클에서 번호 범위 + 제목, 2) 같은 사이클에서 제목이
    하나로 정해지면 그것. 둘 다 안 되면 못 이은 면으로 돌려준다.

    이름이 같은 카드가 여럿이면 부제·뒷면 이름까지 맞는 카드를 고른다. PDF 번호가 틀려 그 카드가 다른 번호에
    있으면 옮기되, 그 자리를 제 번호에서 정확히 맞은 면이 이미 차지했으면 옮기지 않는다(PDF 영어 제목 오타).
    같은 카드·면에 내용이 다른 면이 여럿 붙고 이름이 같은 다른 카드가 비어 있으면(제목으로 못 가르는 판들),
    잘못 붙이느니 버린다."""
    prefix = cycle_prefix(faces, cards)
    pool = [c for c in cards if prefix and code_prefix(c["code"]) == prefix]
    by_pos: dict[int, list[dict]] = {}
    for c in pool:
        by_pos.setdefault(c.get("position"), []).append(c)
    plans: list[tuple[CardFace, list[tuple[dict, str]], tuple[dict, str] | None]] = []
    for f in faces:
        nums = [int(n) for n in re.findall(r"\d+", f.number)]
        near = [c for n in range(nums[0], nums[-1] + 1) for c in by_pos.get(n, [])] if nums else []
        exact = [(c, s) for c in near if (s := _exact_title(f, c))]
        hits = exact or [(c, s) for c in near if (s := _title_side(f, c))]
        moved = None
        if not exact and _has_subtitle(f):
            far = [(c, s) for c in pool if (s := _exact_title(f, c))]
            if len(far) == 1:
                moved = far[0]
        if not hits and not moved:
            hits = [(c, s) for c in pool if (s := _title_side(f, c))]
            if len({norm_title(c["name"]) for c, _ in hits}) != 1:
                hits = []
            elif nums:  # 같은 이름 여러 장이면 번호가 가장 가까운 것
                hits.sort(key=lambda h: abs(h[0].get("position", 0) - nums[0]))
        if suffix := re.search(r"\d([a-z])$", f.number):
            # 같은 번호에 a/b 코드가 따로 있으면 접미사가 맞는 코드, 아니면 b는 뒷면
            same = [h for h in hits if h[0]["code"].endswith(suffix.group(1))]
            hits = same or hits
        plans.append((f, hits, moved))

    def side_of(f: CardFace, c: dict, s: str) -> str:
        if (
            _exact_title(f, c)
            and c.get("back_name")
            and norm_title(c["back_name"]) != norm_title(c["name"])
        ):
            return s  # 앞뒤 이름이 다른 카드(막·의제)는 `面` 표시보다 제목을 믿는다
        side = face_side(f, s)
        suffix = re.search(r"\d([a-z])$", f.number)
        if suffix and suffix.group(1) == "b" and not re.search(r"[a-z]$", c["code"]) and not f.side:
            side = "back"
        return side

    claimed = {
        (h[0][0]["code"], side_of(f, *h[0]))
        for f, h, moved in plans
        if h and not moved and _exact_title(f, h[0][0])
    }
    matched, missed = [], []
    for f, hits, moved in plans:
        if moved and (moved[0]["code"], side_of(f, *moved)) not in claimed:
            hits = [moved]
        if hits:
            c, s = hits[0]
            matched.append((f, c, side_of(f, c, s)))
        else:
            missed.append(f)

    slots: dict[tuple[str, str], list[tuple[CardFace, dict]]] = {}
    for f, c, side in matched:
        slots.setdefault((c["code"], side), []).append((f, c))
    used = {code for code, _ in slots}
    drop, move, names = set(), {}, []
    for (_, side), fs in slots.items():
        if len({re.sub(r"\s", "", f.body) for f, _ in fs}) < 2:
            continue
        f, card = fs[0]
        nums = [int(n) for n in re.findall(r"\d+", f.number)]
        near = range(nums[0], nums[-1] + 1) if nums else range(0)
        sibs = [
            c
            for c in pool
            if c["code"] not in used
            and c.get("position") in near
            and norm_title(c["name"]) == norm_title(card["name"])
        ]
        if not sibs:
            continue
        field = "text" if side == "front" else "back_text"
        if len(fs) == 1 + len(sibs) and len({c.get(field) for c in [card, *sibs]}) == 1:
            # 영어가 같은 판들(막 2c 두 장 등): 어느 쪽에 붙여도 같으니 차례로 나눈다
            move |= {id(f): c for (f, _), c in zip(fs[1:], sibs, strict=True)}
        else:
            drop |= {id(f) for f, _ in fs}
            if len({f.title_ja for f, _ in fs}) == 1:
                # 본문은 어느 판인지 못 가르지만 이름은 같다: 판마다 이름만 남긴다
                names += [(replace(f, body=""), c, side) for c in [card, *sibs]]
    missed += [f for f, _, _ in matched if id(f) in drop]
    matched = [(f, move.get(id(f), c), side) for f, c, side in matched if id(f) not in drop]
    return matched + names, missed


# --- 덧씌움 레코드: ArkhamDB 카드 짝에 일본어 번역을 덧붙인다 ----------------------------------------

SOURCE = "bgg_kotsume_ja_pdf"
TRAIT_LINE = re.compile(r"^[^\s.。]{1,15}(?:\.\s*[^\s.。]{1,15})*\.$")  # 信仰者. ハンター.


def _clean_title(t: str) -> str:
    """`* ゾーイ` → `ゾーイ`, 부제의 바깥 괄호 `(死すべき定めの証)` → `死すべき定めの証`."""
    t = t.strip().lstrip("*").strip()
    return t[1:-1].strip() if t[:1] == "(" and t[-1:] == ")" and t.count("(") == 1 else t


def _same(a: str, b: str | None) -> bool:
    from difflib import SequenceMatcher

    a, b = norm_title(a), norm_title(b)
    return bool(a and b) and (a == b or SequenceMatcher(None, a, b).ratio() >= TITLE_SIM)


def face_records(face: CardFace, card: dict, side: str, lang: str = "ja") -> list[dict]:
    """한 면에서 얻는 덧씌움 레코드: 이름·부제·뒷면 이름·특성. 본문은 따로 맞춘다."""
    en = [_clean_title(x) for x in face.title_en.split(" / ")]
    ja = [_clean_title(x) for x in face.title_ja.split(" / ")]
    out = []

    def add(field: str, text: str) -> None:
        if text:
            out.append({"key": card["code"], "field": field, "lang": lang, "text": text, "source": SOURCE,
                        "face": face.number, "pdf_side": face.side})  # fmt: skip

    if ja and ja[0]:
        if _same(en[0], card.get("name")) or (
            en[0] and _same(" ".join(en[:2]), card["name"] + (card.get("subname") or ""))
        ):
            add("name", ja[0])
            if (
                card.get("subname")
                and len(en) > 1
                and len(ja) > 1
                and _same(en[1], card["subname"])
            ):
                add("subname", ja[1])
        elif _same(en[0], card.get("back_name")):
            add("back_name", ja[0])
    field = "traits" if side == "front" else "back_traits"
    first = face.body.split("\n", 1)[0].strip()
    if card.get(field) and TRAIT_LINE.match(first.replace("。", ".")):
        n_en = len([t for t in card[field].split(".") if t.strip()])
        n_ja = len([t for t in first.replace("。", ".").split(".") if t.strip()])
        if n_en == n_ja:
            add(field, first)
    return out


# --- 본문·플레이버: 문단을 영어 줄에 뜻 유사도로 붙인다 ------------------------------------------------

# AHLCGSymbol 글자 → ArkhamDB 표기. 줄 수가 같은 면에서 영어 아이콘과 위치로 맞춰 얻었다(n→action 207회 등).
ICONS = {
    "n": "[action]", "r": "[reaction]", "f": "[fast]", "w": "[willpower]", "i": "[intellect]", "c": "[combat]",
    "a": "[agility]", "?": "[wild]", "p": "[per_investigator]", "E": "[elder_sign]", "T": "[auto_fail]",
    "S": "[skull]", "C": "[cultist]", "A": "[tablet]", "L": "[elder_thing]", "G": "[guardian]", "K": "[seeker]",
    "R": "[rogue]", "M": "[mystic]", "V": "[survivor]", "b": "- ", "e": "→",
}  # fmt: skip


# 초기 PDF(코어·던위치 등)는 아이콘을 그림으로 넣었다. 그림 지문(md5 앞 8자리) → ArkhamDB 표기.
# 줄 수가 같은 면에서 영어 아이콘과 위치로 맞춘 것(58dbe795→action 72/72 등)과, 덱 구성 줄의 클래스 이름 문맥으로 정했다.
# 카오스 토큰 나열(82002b)·조우 세트 기호·지도 화살표 그림은 넣지 않았다(`{img:…}`로 남는다).
ICON_IMAGES = {
    "58dbe795": "[action]", "154e0f8f": "[willpower]", "195fa9ff": "[agility]", "90616a0e": "[agility]",
    "4a6bb281": "[combat]", "de4d68fd": "[combat]", "a5b64f72": "[combat]", "fef05df9": "[intellect]",
    "30dfdcaf": "[reaction]", "f15761c9": "[reaction]", "5d7d484c": "[skull]", "d1b14222": "[elder_sign]",
    "81d20b4a": "[elder_sign]", "3c0e1e2a": "[auto_fail]", "bf4ab236": "[tablet]", "7979d131": "[cultist]",
    "c7db9c2a": "[elder_thing]", "d01d97b4": "[per_investigator]", "40932641": "[per_investigator]",
    "e81a1311": "[wild]", "44c776b4": "[guardian]", "506f0bea": "[seeker]", "d0fb671b": "[mystic]",
    "54d26537": "[mystic]", "54601282": "[rogue]", "b494d14d": "[survivor]", "269db36e": "[fast]",
    # 시나리오 참조 카드의 카오스 토큰(시나리오마다 그림이 다르다). 혼자 한 줄인 그림은 같은 카드의 나머지가
    # cultist·tablet·elder_thing이고 다음 문단이 [skull] 줄의 번역이라 skull로 정했다.
    "dfc5dce6": "[skull]", "5de50ffb": "[skull]", "f03cd3ed": "[skull]", "6d5a204f": "[skull]",
    "67d4b1aa": "[cultist]", "961eeeaf": "[cultist]", "33765d1b": "[cultist]", "0217396a": "[cultist]",
    "bfea476e": "[tablet]", "d8d0c521": "[tablet]", "75e0c3c4": "[tablet]", "c0e55691": "[tablet]",
    "f888da7a": "[elder_thing]", "834921f4": "[elder_thing]", "01be47df": "[elder_thing]", "47d5e119": "[elder_thing]",
}  # fmt: skip


def icon_tags(text: str) -> str:
    """`{sym:n}`·`{img:58dbe795}` → `[action]`. 모르는 것은 그대로 남긴다(쓰는 쪽이 센다)."""
    text = re.sub(r"\{sym:(.)\}", lambda m: ICONS.get(m.group(1), m.group(0)), text)
    return re.sub(r"\{img:(\w+)\}", lambda m: ICON_IMAGES.get(m.group(1), m.group(0)), text)


ICON_ONLY = re.compile(r"^(?:\{(?:sym|img):\w+\}\s*)+$")
PARA_END = ("。", "」", "”", '"', ")", "!", "?", ".", "…", ":")
PARA_START = re.compile(r"^(\{sym:|強制|発覚|勝利|目的|探索者|–|-|・|\d+\.|「|“|──)")


def ja_units(face: CardFace, card: dict) -> list[str]:
    """일본어 문단. PDF가 고정 폭으로 끊은 줄을 문장 끝이 아니면 다음 줄과 잇는다. 특성 줄은 뺀다."""
    lines = [ln for ln in face.body.split("\n") if ln.strip()]
    if (
        lines
        and (card.get("traits") or card.get("back_traits"))
        and TRAIT_LINE.match(lines[0].replace("。", "."))
    ):
        lines = lines[1:]
    out: list[str] = []
    for ln in lines:
        icon_only = out and ICON_ONLY.match(out[-1])  # 아이콘만 있는 줄은 다음 줄의 머리다
        if out and (icon_only or (not out[-1].endswith(PARA_END) and not PARA_START.match(ln))):
            out[-1] += ln
        else:
            out.append(ln)
    return [icon_tags(x) for x in out]


def en_units(card: dict, side: str) -> list[tuple[str, int, str]]:
    """영어 줄: (칸, 줄 번호, 글). 칸은 text/flavor, 뒷면이면 back_text/back_flavor."""
    pre = "" if side == "front" else "back_"
    return [
        (pre + f, i, ln)
        for f in ("text", "flavor")
        for i, ln in enumerate((card.get(pre + f) or "").split("\n"))
        if ln.strip()
    ]


def align_units(sim, threshold: float) -> tuple[float, dict[int, list[int]]]:
    """순서를 지키는 다대일 정렬: 일본어 문단 j마다 영어 줄 하나를 고르거나 버린다. 고른 영어 줄 번호는 j를 따라
    줄지 않는다(여러 문단이 한 줄에 붙을 수 있다). 점수 = 고른 칸의 (유사도 - threshold) 합.
    반환: (점수, 영어 i → 일본어 문단 번호들)."""
    n, m = sim.shape
    if n == 0 or m == 0:
        return 0.0, {}
    # 상태 k: 지금까지 고른 영어 줄 번호의 최댓값 + 1 (0 = 아직 없음)
    dp = [0.0] + [float("-inf")] * n
    trail: list[list[tuple[int, int | None]]] = []  # 문단마다 상태 k ← (이전 상태, 고른 줄)
    for j in range(m):
        new = list(dp)
        back: list[tuple[int, int | None]] = [(k, None) for k in range(n + 1)]
        best_prev, best_k = float("-inf"), 0
        for k in range(1, n + 1):
            if dp[k - 1] > best_prev:
                best_prev, best_k = dp[k - 1], k - 1
            if dp[k] > best_prev:  # 같은 줄에 또 붙이기
                best_prev, best_k = dp[k], k
            take = best_prev + float(sim[k - 1, j]) - threshold
            if take > new[k]:
                new[k], back[k] = take, (best_k, k - 1)
        dp = new
        trail.append(back)
    k = max(range(n + 1), key=lambda x: dp[x])
    score = dp[k]
    out: dict[int, list[int]] = {}
    for j in range(m - 1, -1, -1):
        prev, chosen = trail[j][k]
        if chosen is not None:
            out.setdefault(chosen, []).insert(0, j)
        k = prev
    return score, out


def best_alignment(
    en: list[tuple[str, int, str]], sim, threshold: float
) -> tuple[list[tuple[str, int, str]], dict[int, list[int]]]:
    """본문 먼저/플레이버 먼저 두 순서로 정렬해 점수가 높은 쪽(액트·아젠다 앞면은 플레이버가 먼저 인쇄된다)."""
    order_a = list(range(len(en)))
    order_b = [k for k, u in enumerate(en) if "flavor" in u[0]] + [
        k for k, u in enumerate(en) if "flavor" not in u[0]
    ]
    best = None
    for order in (order_a, order_b):
        sc, al = align_units(sim[order], threshold)
        if best is None or sc > best[0]:
            best = (sc, [en[k] for k in order], al)
    return best[1], best[2]


# 일부 영어 줄에만 문단이 붙은 칸(일본어 쪽에서 두 줄이 한 문단으로 합쳐진 경우)을 받아들이는 길이 비율 범위.
# 모든 줄이 맞은 칸 3,361개의 일본어/영어 글자 수 비율 5~95% 구간(2026-12-07).
PARTIAL_RATIO = (0.44, 0.81)


def _letters(t: str) -> int:
    return len(re.sub(r"\[[a-z_]+\]|<[^>]+>|\s", "", t))


def body_records(card: dict, en: list[tuple[str, int, str]], ja: list[str], assigned: dict[int, list[int]],
                 face: CardFace, lang: str = "ja") -> list[dict]:  # fmt: skip
    """칸(text/flavor)마다 레코드. 모든 영어 줄에 문단이 붙으면 줄 수를 맞춰 쓴다(TM이 줄 단위로 쪼갠다).
    일부만 붙었으면 길이 비율이 `PARTIAL_RATIO` 안일 때만 칸 전체를 한 줄로 쓴다(`partial`)."""
    out = []
    for fld in dict.fromkeys(f for f, _, _ in en):
        idx = [k for k, (f, _, _) in enumerate(en) if f == fld]
        got = [k for k in idx if k in assigned]
        if not got:
            continue
        if len(got) == len(idx):
            text, partial = "\n".join("".join(ja[j] for j in assigned[k]) for k in idx), False
        else:
            text, partial = "".join(ja[j] for k in got for j in assigned[k]), True
            ratio = _letters(text) / max(1, _letters("".join(en[k][2] for k in idx)))
            if not PARTIAL_RATIO[0] <= ratio <= PARTIAL_RATIO[1]:
                continue
        out.append({"key": card["code"], "field": fld, "lang": lang, "text": text, "source": SOURCE,
                    "face": face.number, "pdf_side": face.side, "partial": partial})  # fmt: skip
    return out


# --- 규칙 참조서(Rules Reference) 용어집 항목 ---------------------------------------------------------

_RR_EN_LINE = re.compile(r"\s*<([A-Za-z][^<>]{0,60})>\s*")
_RR_SUB = re.compile(r"\s*([^\s<>、。]{1,20})<([A-Z][^<>]{1,50})>\s*")
_RR_APPENDIX = re.compile(r"^付録\s*I\b|^付録 ?I:")


def rules_reference_entries(text: str) -> list[tuple[str, str, str]]:
    """팬 번역 규칙 참조서의 용어집 항목: (일본어 제목, 영어 제목, 본문).

    항목은 `일본어 제목` 줄, 빈 줄, `<English>` 줄로 시작한다(`能力` / `<Ability>`). 본문 중간의 한 줄짜리 소제목
    (`持続能力<Constant Ability>`)도 항목으로 나눈다. 부록(`付録 I`)에서 끝낸다. 본문은 줄을 이어 붙이고
    (일본어라 띄어 쓰지 않는다) 쪽 번호와 원어 병기 `<…>`를 지운다.
    """
    lines = [ln for ln in text.replace("\f", "").split("\n")]
    starts: list[tuple[int, int, str, str]] = []  # (시작 줄, 본문 시작 줄, 일본어, 영어)
    for i in range(len(lines) - 2):
        if (
            lines[i].strip()
            and "<" not in lines[i]
            and not lines[i + 1].strip()
            and (m := _RR_EN_LINE.fullmatch(lines[i + 2]))
        ):
            starts.append((i, i + 3, lines[i].strip(), m.group(1).strip()))
        elif starts and (m := _RR_SUB.fullmatch(lines[i])):
            starts.append((i, i + 1, m.group(1), m.group(2).strip()))
    if not starts:
        return []
    end = next(
        (i for i in range(starts[-1][1], len(lines)) if _RR_APPENDIX.match(lines[i].strip())),
        len(lines),
    )
    out = []
    for k, (_, body_start, ja, en) in enumerate(starts):
        stop = starts[k + 1][0] if k + 1 < len(starts) else end
        body = [
            ln.strip()
            for ln in lines[body_start:stop]
            if ln.strip() and not PAGE_FOOTER.match(ln.strip())
        ]
        text_ = re.sub(
            r"[\ue000-\uf8ff]", "・", re.sub(r"<[^<>]*>", "", "".join(body))
        )  # 글머리 기호(사용자 정의 영역 글꼴)
        out.append((ja, en, re.sub(r"\s+", " ", text_).strip()))
    return out

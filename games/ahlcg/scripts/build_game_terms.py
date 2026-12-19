"""게임 용어 보강 파일(`game_terms_processed.json` 형식)을 만든다.

    uv run python games/ahlcg/scripts/build_game_terms.py [--out $DATA/generated/game_terms/<lang>] [--lang ko]

입력(docs/DATA.md):
- `games/ahlcg/data/game_terms_manual.json`: 영어 표제어와 번역(사람이 정함). 항목 목록과 번역의 기준이다.
- `games/ahlcg/data/game_terms_overrides.json`: 문형 틀(usage_pattern), 분류, 정의의 사람 결정분과 예문 고를 때의 정규식.
- `games/ahlcg/data/game_terms_base.json`: 3차 평가 때의 보강 결과(정의·관련 규칙·문맥 키워드·분류). 예문과 대상 언어 규칙은
  여기서 다시 만드므로 뺐다. 정의·관련 규칙·문맥 키워드를 이어받는다.
  ArkhamDB에서 온 카드 종류·진영 항목(manual에 없는 것)도 여기서 이어받는다.
- `$DATA/generated/card_pairs/translation_memory_final.json`: 예문. LLM이 지어낸 예문 대신 TM 실제 쌍을 쓴다.
  공식 번역이 적은 장소·음모·시나리오 쪽 예문을 먼저 고른다.
- `--rulebook`(기본 `$DATA/generated/rulebook/`, `games/ahlcg/scripts/build_rulebook.py`)의 `Rule_Reference_<lang>.md`(없으면 저장소 `games/ahlcg/data/rulebooks/`): 대상 언어 규칙서. 같은 항목의 첫 문장들을 `relevant_rule_<lang>`으로 붙인다.

id는 기존 규칙 uuid5("gt|<영어>")라 영어가 같으면 같은 항목이다. 출력 디렉터리에 `manifest.json`을 쓴다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.card_pairs import stable_id  # noqa: E402
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402

MAIN_TYPES = ("location", "treachery", "enemy", "act", "agenda", "scenario", "story", "arkhamcards")


def term_rx(en: str, regex: dict[str, str]) -> re.Pattern[str]:
    if en in regex:
        return re.compile(regex[en])
    s = re.sub(r"\(.*?\)|\[.*?\]|\"|\.\.\.|…", " ", en).strip()
    parts = [x.strip() for x in re.split(r",| and |/", s) if x.strip()]
    return re.compile(r"\b(" + "|".join(re.escape(x) for x in parts) + r")\b", re.I)


def ko_stem(text: str) -> str:
    s = re.sub(r"[~“”\"()\[\]]|\.\.\.", " ", text)
    s = re.sub(r"(하다|되다|합니다|됩니다|습니다|다)$", "", s.strip())
    words = [w for w in s.split() if len(w) >= 2]
    return words[0] if words else s.strip()


def line_pairs(tm: list[dict], lang: str) -> list[tuple[str, str, str]]:
    out = []
    for x in tm:
        tgt = x["translations"].get(lang)
        en = x["source_text"].strip()
        if tgt and 12 <= len(en) <= 170 and not en.startswith(("<i>", '"', "“")):
            out.append((x["metadata"].get("type_code") or "", en, tgt.strip()))
    return out


def pick_example(en: str, tgt: str, pairs: list[tuple[str, str, str]], regex: dict[str, str]) -> dict | None:
    rx, stem = term_rx(en, regex), ko_stem(tgt)
    for main in (True, False):
        cand = [p for p in pairs if (p[0] in MAIN_TYPES) == main and rx.search(p[1]) and stem in p[2]]
        if cand:
            tc, e, t = min(cand, key=lambda p: abs(len(p[1]) - 90))
            return {"en": e, "tgt": t, "source_type": tc}
    return None


def rule_sections(path: Path) -> dict[str, str]:
    out, head, body = {}, None, []
    for line in path.read_text(encoding="utf-8").split("\n") + ["## END"]:
        if line.startswith("#"):
            if head:
                out[head] = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(x.strip() for x in body if x.strip()))
            head, body = line.lstrip("# ").strip(), []
        else:
            body.append(line)
    return out


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manual", type=Path, default=game_data_dir() / "game_terms_manual.json")
    ap.add_argument("--overrides", type=Path, default=game_data_dir() / "game_terms_overrides.json")
    ap.add_argument("--base", type=Path, default=game_data_dir() / "game_terms_base.json")
    ap.add_argument("--tm", type=Path, default=data / "generated/card_pairs/translation_memory_final.json")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--rulebook", type=Path, default=data / "generated/rulebook")
    ap.add_argument("--out", type=Path, help="기본 $DATA/generated/game_terms/<lang>")
    args = ap.parse_args(argv)
    args.out = args.out or data / "generated" / "game_terms" / args.lang

    manual = json.loads(args.manual.read_text(encoding="utf-8"))
    ov = json.loads(args.overrides.read_text(encoding="utf-8"))
    overrides, regex = ov["overrides"], ov["example_regex"]
    base = {x["id"]: x for x in json.loads(args.base.read_text(encoding="utf-8"))}
    pairs = line_pairs(json.loads(args.tm.read_text(encoding="utf-8")), args.lang)
    rule_path = args.rulebook / f"Rule_Reference_{args.lang}.md"
    if not rule_path.exists():  # 비공식 번역 규칙서처럼 저장소에 둔 것(games/<game>/data/rulebooks/)
        rule_path = game_data_dir() / "rulebooks" / rule_path.name
    rules_tgt = rule_sections(rule_path) if rule_path.exists() else {}

    manual_ids = set()
    out = []
    for m in manual:
        en = m["en"]
        gid = stable_id("gt", en)
        manual_ids.add(gid)
        prev = base.get(gid)
        item = json.loads(json.dumps(prev)) if prev else {
            "id": gid, "source_lang": "en", "source_text": en, "translations": {"en": en},
            "metadata": {"category": "manual", "code": "manual", "enrichment": {"context_keywords": None, "relevant_rule": None}},
        }  # fmt: skip
        item["translations"].update({k: v for k, v in m.items() if k != "en" and v})
        out.append(item)
    out += [json.loads(json.dumps(x)) for gid, x in base.items() if gid not in manual_ids]  # ArkhamDB 카드 종류·진영 등

    for item in out:
        en, enr = item["source_text"], item["metadata"].setdefault("enrichment", {})
        for k, v in overrides.get(en, {}).items():
            # 문형 틀은 언어별이다. 대상 언어 값이 없으면 3차 보강의 영어 예시 틀(있으면)을 두지 않고 비운다
            enr[k] = (v or {}).get(args.lang) if k == "usage_pattern" else v
        up = enr.get("usage_pattern")
        if isinstance(up, list) or (isinstance(up, str) and re.fullmatch(r"\[.*\]", up.strip())):
            enr["usage_pattern"] = None  # 3차 보강의 깨진 값(['action'], "['s']" 등)
        tgt = item["translations"].get(args.lang)
        ex = pick_example(en, tgt, pairs, regex) if tgt else None
        enr["example_sentences"] = {"en": ex["en"], args.lang: ex["tgt"]} if ex else None
        enr["example_source_type"] = ex["source_type"] if ex else None
        heads = [h for h in (tgt, (tgt or "").strip("~ ")) if h]
        sec = next((rules_tgt[h] for h in heads if h in rules_tgt), None)
        enr[f"relevant_rule_{args.lang}"] = " ".join(re.split(r"(?<=[.다])\s+|(?<=。)", sec)[:2]) if sec else None

    out.sort(key=lambda x: x["id"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "game_terms_processed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    no_ex = sum(1 for x in out if not x["metadata"]["enrichment"]["example_sentences"])
    write_manifest(args.out, script="games/ahlcg/scripts/build_game_terms.py", args=vars(args),
                   inputs=[args.manual, args.overrides, args.base, args.tm, *([rule_path] if rules_tgt else [])],
                   outputs={"game_terms_processed.json": len(out), "no_example": no_ex})  # fmt: skip
    print(f"용어 {len(out)}개(manual {len(manual)}), 예문 없음 {no_ex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

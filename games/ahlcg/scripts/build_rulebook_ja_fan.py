"""팬 번역 규칙 참조서(BGG kotsume, 2016-10-11판)의 용어집 항목을 `Rule_Reference_ja.md`로 옮긴다.

    uv run python games/ahlcg/scripts/build_rulebook_ja_fan.py [--src ZIP] [--manual FILE] [--out DIR]

- 입력: `$DATA/external/bgg_ahlcg_ja/ahc_rules_J_20161011_tr2.zip` 안의 `RulesReferenceBook_*_J_*.pdf`.
  읽기·항목 나누기는 `games.ahlcg.adapters.ja_fan_pdf.rules_reference_entries`.
- 제목: 항목의 영어 제목이 게임 용어(`games/ahlcg/data/game_terms_manual.json`)의 영어와 같으면(대소문자·복수형 무시)
  그 용어의 일본어 확정값을 제목으로 쓴다. `build_game_terms.py`가 제목 = 대상 언어 용어로 항목을 찾기 때문이다.
  같은 용어가 없으면 팬 번역 제목을 그대로 둔다.
- 출력 `--out`(기본 `$DATA/generated/rulebook_ja_fan/`): `Rule_Reference_ja.md`, `manifest.json`.
  게임 용어를 만들 때 `build_game_terms.py --lang ja --rulebook <이 폴더>`로 읽는다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.ja_fan_pdf import read_pdf, rules_reference_entries  # noqa: E402
from src.core.games import game_data_dir, local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402


def en_key(s: str) -> str:
    """영어 제목 비교 열쇠: 소문자, 따옴표·괄호 기호 없이, 낱말마다 복수형을 단수로(abilities→ability, cards→card)."""
    s = re.sub(r"[“”\"'()\[\].…]", " ", s.lower())
    words = [re.sub(r"ies$", "y", w) if len(w) > 4 else w for w in s.split()]
    words = [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words
    ]
    return " ".join(words)


# 팬 규칙서(1판)와 게임 용어 표제어의 표기가 다른 것: 팬 영어 제목 → 용어 영어
EN_ALIASES = {
    "class": "Classes",
    "card type": "Cardtypes",
    "investigator phase": "Investigation Phase",
}


def en_candidates(en: str) -> list[str]:
    """영어 제목과, 한 제목에 든 용어들(`Attacker, Attacked`, `Automatic Failure/Success` → Automatic Failure,
    Automatic Success, `In Play and Out of Play`). 짧은 조각은 첫 조각의 앞 낱말을 붙인다(Success → Automatic Success)."""
    parts = [p.strip() for p in re.split(r",|/| and ", en) if p.strip()]
    out = [en, *parts]
    if len(parts) > 1:
        head = parts[0].split()
        for p in parts[1:]:
            if len(p.split()) < len(head):
                out.append(" ".join(head[: len(head) - len(p.split())] + p.split()))
    return out + [EN_ALIASES[en_key(c)] for c in out if en_key(c) in EN_ALIASES]


def term_parts(term: str) -> list[str]:
    """용어의 글자 조각: `疲弊、疲弊状態` → [疲弊, 疲弊状態], `X は…の数` → [は, の数] 중 2자 이상만."""
    parts = re.split(r"[、/,]|X|…|\[\.\.\.\]|\s+", term)
    return [p for p in (x.strip("『』 ") for x in parts) if len(p) >= 2]


def excerpt(body: str) -> str:
    """`build_game_terms.py`가 `relevant_rule_ja`로 쓰는 앞 두 문장(같은 나눔 규칙)."""
    return " ".join(re.split(r"(?<=[.다])\s+|(?<=。)", body)[:2])


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src", type=Path, default=data / "external/bgg_ahlcg_ja/ahc_rules_J_20161011_tr2.zip"
    )
    ap.add_argument("--manual", type=Path, default=game_data_dir() / "game_terms_manual.json")
    ap.add_argument("--out", type=Path, default=data / "generated/rulebook_ja_fan")
    args = ap.parse_args(argv)

    with zipfile.ZipFile(args.src) as z:
        name = next(n for n in z.namelist() if "RulesReference" in n and n.lower().endswith(".pdf"))
        text, info = read_pdf(Path(name), z.read(name))
    entries = rules_reference_entries(text)
    terms = {
        en_key(x["en"]): x
        for x in json.loads(args.manual.read_text(encoding="utf-8"))
        if x.get("ja")
    }
    # 항목마다 우리 용어(여럿일 수 있다)
    resolved = [
        (ja, en, body, list(dict.fromkeys(terms[k]["ja"] for c in en_candidates(en) if (k := en_key(c)) in terms)))
        for ja, en, body in entries
    ]  # fmt: skip
    # 팬 표기: 팬 제목 조각 중 우리 용어 어휘(모든 일본어 용어 조각)와 겹치지 않는 것(プレイを去る, 修飾子).
    # 우리 어휘를 담거나 어휘에 담긴 것(疲弊した, ダメージ), 앞 4자가 같은 활용형(脇に避ける)은 같은 말로 본다
    vocab = {t for x in terms.values() for t in term_parts(x["ja"])}
    variants = sorted({
        part for ja, _, _, heads in resolved if heads for part in term_parts(ja)
        if not any(t in part or part in t or t[:4] == part[:4] for t in vocab if len(t) >= 2)
    })  # fmt: skip
    lines = [f"# Rules Reference (ja, fan translation {Path(name).name})", ""]
    matched, unmatched, dropped = [], [], []
    for ja, en, body, heads in resolved:
        (matched if heads else unmatched).append(en)
        shown = excerpt(body)  # build_game_terms.py가 프롬프트에 쓰는 앞 두 문장
        for head in heads or [ja]:
            # 표기가 우리 용어와 다르면 넣지 않는다(그 용어는 영어 정의로 남는다): 자기 용어가 없거나, 팬 표기가 있거나
            own = not heads or any(t in shown for t in term_parts(head))
            hits = [v for v in variants if v in shown]
            if not own or hits:
                dropped.append(
                    {"term": head, "en": en, "own_term_missing": not own, "fan_wording": hits}
                )
                continue
            lines += [
                f"## {head}",
                "",
                body,
                "",
            ]  # 제목 아래 줄은 모두 본문으로 읽힌다(주석도 넣지 않는다)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "Rule_Reference_ja.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"entries {len(entries)}, matched to game terms {len(matched)}, kept fan heading {len(unmatched)}"
    )
    print("not matched:", unmatched)
    print(f"fan wordings {len(variants)}: {variants}")
    print(f"dropped (left to the English definition) {len(dropped)}:")
    for d in dropped:
        print("  ", d)
    write_manifest(
        args.out, script="games/ahlcg/scripts/build_rulebook_ja_fan.py", args=vars(args),
        inputs=[args.src, args.manual],
        outputs={"Rule_Reference_ja.md": len(entries), "matched": len(matched), "dropped": dropped,
                 "fan_wordings": variants, "pdf": name, "read": info},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

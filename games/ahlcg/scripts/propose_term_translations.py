"""번역이 없는 특성·능력 키워드의 번역 후보를 만들어 큐레이션 파일에 넣는다(언어 무관).

    uv run python games/ahlcg/scripts/propose_term_translations.py --file games/ahlcg/data/ability_keywords.json --kind keyword --lang ko \\
        [--out PATH] [--terms Predator,Doomed] [--limit 10] [--dry-run] [--key-file PATH] [--cards project.json]

기본 입력은 docs/DATA.md를 따른다: 짝·TM·고유명사 `$DATA/generated/card_pairs/`,
게임 용어 `$DATA/generated/game_terms/`, 규칙 `$DATA/external/arkham-cards-data`, 큐레이션 파일 저장소 `data/`.
`--out`이 없으면 `--file`을 고친다. 변경은 `git diff`로 검토한다.

- 대상: `--file`(큐레이션 형식: translations[lang]이 문자열 또는 [선택, 후보…, "__CURATED__"])에서 대상 언어 값이
  없는 항목, 그리고 공식 번역이 갈려 확정 전 후보 목록만 있고 생성 결과(`metadata.generated[lang]`)가 없는 항목.
  갈린 항목은 공식 번역별 카드 수(`metadata.votes[lang]`)를 함께 보내 그중 무엇이 맞는지 근거를 받는다.
- 자료: 규칙서·ArkhamCards 캠페인 안내서의 규칙 정의, 관련 카드(종류별 수 포함), 관련 TM, 다른 언어 번역,
  이미 쓰이는 용어 목록.
- `--cards`: 번역할 카드 묶음(카드 배열 또는 arkham.build 팬메이드 project.json). 관련 카드와 본문 언급을 여기서
  먼저 모은다. `--file`이 없으면 이 묶음의 특성 중 공식 `traits.json`에 없는 것으로 새 큐레이션 파일을 만든다.
- 기본 번역 파이프라인(`bgtrans cli=...`, Hydra `llm` 설정)과 별개다. 키워드·특성 같은 기반 번역 자료를 만들 때만 쓴다.
- 모델: `claude-opus-5-5`(2026-11-29 시험으로 선택). 거절되면 서버 쪽 대체 모델로 다시 돈다(fallbacks "default").
- 프롬프트 캐시: 시스템 프롬프트(지침·확정 용어·이미 쓰이는 용어)는 실행 동안 고정하고 캐시한다.
  용어별 자료는 사용자 메시지로 보낸다. 호출마다 캐시 읽기·쓰기 토큰을 출력한다.
- 결과: 후보를 확정 안 된 목록으로 넣고 근거·겹침을 `metadata.generated`에 남겨 `--out`에 쓴다.
  확정은 사람이 `python -m src.data_generation.keywords curate`로 한다.
- `--dry-run`: 모델을 부르지 않고 프롬프트를 `<out>.prompts/`에 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from games.ahlcg.adapters.term_proposals import (  # noqa: E402
    apply_proposal,
    build_bundle,
    build_user_message,
    load_cards,
    load_sources,
    parse_response,
    render_system,
    unknown_traits,
)
from src.core.games import game_data_dir, game_dir, local_data_dir  # noqa: E402
from src.data_generation.keywords import CURATED_FLAG  # noqa: E402
from src.language_mapping import get_language_name  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MODEL = "claude-opus-5-5"


def needs_proposal(item: dict, lang: str) -> bool:
    """값이 없거나, 확정 전 후보 목록(공식 번역이 갈림)에 생성 결과가 아직 없는 항목."""
    val = item.get("translations", {}).get(lang)
    if not val:
        return True
    unconfirmed = isinstance(val, list) and val[-1] != CURATED_FLAG
    return unconfirmed and lang not in item.get("metadata", {}).get("generated", {})


def official_votes(item: dict, lang: str) -> dict[str, int] | None:
    """공식 번역이 갈린 항목의 번역별 카드 수. 값이 없던 항목은 None."""
    return item.get("metadata", {}).get("votes", {}).get(lang) if item["translations"].get(lang) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = local_data_dir("ahlcg")
    ap.add_argument("--file", required=True, type=Path, help="큐레이션 파일")
    ap.add_argument("--kind", required=True, choices=["trait", "keyword"])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="결과 파일. 없으면 --file을 고친다(값이 없는 항목에 후보만 더하고 확정값은 건드리지 않는다)")  # fmt: skip
    ap.add_argument("--terms", default=None, help="쉼표로 구분한 영어 표제어만")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--key-file", type=Path, default=None, help="없으면 ANTHROPIC_API_KEY")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--pairs", type=Path, default=data / "generated/card_pairs/pairs.jsonl")
    ap.add_argument("--tm", type=Path, default=data / "generated/card_pairs/translation_memory_final.json")
    ap.add_argument("--rulebook-en", type=Path, default=data / "generated/rulebook/Rule_Reference_en.md")
    ap.add_argument("--arkhamcards", type=Path, default=data / "external/arkham-cards-data")
    ap.add_argument("--proper-nouns", type=Path, default=data / "generated/card_pairs/proper_nouns_final.json")
    ap.add_argument("--cards", type=Path, default=None, help="번역할 카드 묶음(카드 배열 또는 project.json)")
    ap.add_argument("--glossary", type=Path, action="append",
                    default=None, help="이미 쓰이는 용어를 모을 파일(여러 번)")  # fmt: skip
    args = ap.parse_args(argv)
    args.out = args.out or args.file

    glossaries = args.glossary or [p for p in (data / "generated/game_terms" / args.lang / "game_terms_processed.json",
                                               game_data_dir() / "traits.json",
                                               game_data_dir() / "ability_keywords.json") if p.exists()]  # fmt: skip
    # 문체 기준(확정 용어)은 그 종류의 공식 큐레이션 파일이다. 새 확장의 파일에는 확정값이 없다.
    official = game_data_dir() / ("traits.json" if args.kind == "trait" else "ability_keywords.json")
    if not args.file.exists():
        if not (args.cards and args.kind == "trait"):
            raise SystemExit(f"{args.file}이 없다. 새 파일은 --cards와 --kind trait로만 만든다")
        known = [x["source_text"] for x in json.loads(official.read_text(encoding="utf-8"))]
        seed = [{"source_lang": "en", "source_text": t, "translations": {"en": t},
                 "metadata": {"category": "trait", "source": args.cards.name}}
                for t in unknown_traits(load_cards(args.cards), known)]  # fmt: skip
        args.file.parent.mkdir(parents=True, exist_ok=True)
        args.file.write_text(json.dumps(seed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"새 특성 {len(seed)}개로 {args.file}을 만들었다")
    items = json.loads(args.file.read_text(encoding="utf-8"))
    src = load_sources(pairs_path=args.pairs, tm_path=args.tm, rulebook_en=args.rulebook_en,
                       arkhamcards=args.arkhamcards, lang=args.lang, glossary_files=[*glossaries, args.file],
                       style_file=official, proper_nouns_file=args.proper_nouns, cards_file=args.cards)  # fmt: skip
    lang_name = get_language_name(args.lang)
    system = render_system(game_dir() / "profile.json", src, lang_name)
    wanted = set(args.terms.split(",")) if args.terms else None
    targets = [i for i, x in enumerate(items) if needs_proposal(x, args.lang)
               and (wanted is None or x["source_text"] in wanted)][: args.limit]  # fmt: skip
    print(f"대상 {len(targets)}개 / 전체 {len(items)}개")
    if args.dry_run:
        pdir = args.out.with_suffix(".prompts")
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "_system.txt").write_text(system, encoding="utf-8")
        for i in targets:
            term = items[i]["source_text"]
            (pdir / f"{term.replace('/', '_')}.txt").write_text(
                build_user_message(build_bundle(term, args.kind, src, args.lang), lang_name,
                                   official_votes(items[i], args.lang)), encoding="utf-8"  # fmt: skip
            )
        print(f"프롬프트: {pdir}")
        return 0

    key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
    client = anthropic.Anthropic(api_key=key, timeout=600)
    for n, i in enumerate(targets, 1):
        term = items[i]["source_text"]
        user = build_user_message(build_bundle(term, args.kind, src, args.lang), lang_name,
                                  official_votes(items[i], args.lang))  # fmt: skip
        r = client.beta.messages.create(
            model=args.model, max_tokens=16000, betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )  # fmt: skip
        u = r.usage
        cache = f"캐시 읽기 {u.cache_read_input_tokens or 0}, 쓰기 {u.cache_creation_input_tokens or 0}, 그 외 {u.input_tokens}"
        if r.stop_reason == "refusal":
            raise RuntimeError(f"거절됨: {term}")
        proposal = parse_response("".join(b.text for b in r.content if b.type == "text"))
        items[i] = apply_proposal(items[i], args.lang, proposal, r.model, src.used_terms, src.proper_nouns)
        gen = items[i]["metadata"]["generated"][args.lang]
        clash = {**gen["collisions"], **{k: f"고유명사 {v}" for k, v in gen["proper_noun_overlap"].items()}}
        print(f"[{n}/{len(targets)}] {term} → {proposal['best']}  ({cache})" + (f"  겹침: {clash}" if clash else ""),
              flush=True)  # fmt: skip
        args.out.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 같은 실행 안에서 두 용어가 같은 1순위를 받았는지(시스템 프롬프트를 고정하므로 실행 중에는 목록에 더하지 않는다)
    bests = [(items[i]["source_text"], items[i]["metadata"]["generated"][args.lang]["best"]) for i in targets]
    dup = {b for _, b in bests if sum(1 for _, x in bests if x == b) > 1}
    if dup:
        print("같은 1순위를 받은 용어:", [(t, b) for t, b in bests if b in dup])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""번역이 없는 고유명사(카드 이름, 조우 세트·시나리오·팩 이름)의 번역 후보를 만들어 큐레이션 파일에 넣는다(언어 무관).

    uv run python games/ahlcg/scripts/propose_proper_noun_translations.py --lang ko [--file games/ahlcg/data/proper_nouns.json]
        [--groups pack:cob,pack:wog] [--limit-groups 2] [--dry-run] [--key-file PATH]

- 씨앗: 생성 파일(`--proper-nouns`, 기본 `$DATA/generated/card_pairs/proper_nouns_final.json`)에서 대상 언어 값이
  없는 항목을 `--file`(기본 저장소 `games/ahlcg/data/proper_nouns.json`)에 더한다. 기존 항목과 확정값은 그대로 둔다.
- 대상: 대상 언어 값과 생성 결과가 모두 없는 항목. 팩(카드 이름) 또는 종류(조우 세트 등)별로 묶어 한 번에 보낸다.
- 자료와 지침: `games/ahlcg/adapters/proper_noun_proposals.py`. 번역 파이프라인(`bgtrans cli=...`)과 별개다.
- 모델: `claude-opus-5-5`. 거절되면 서버 쪽 대체 모델로 다시 돈다(fallbacks "default").
- 결과: 묶음마다 `--file`에 바로 쓴다(중간에 멈춰도 다시 돌리면 남은 묶음만 한다). 변경은 `git diff`로 검토한다.
  확정은 `python -m src.data_generation.keywords curate --lang ko --file games/ahlcg/data/proper_nouns.json [--approve-certain]`.
- 끝나면 `review`로 결과를 검사한다(구성 요소 누락, 같은 1순위, 공식 번역과 겹침 → 모호로 내린다). `--review-only`는 검사만 한다.
- `--dry-run`: 모델을 부르지 않고 씨앗만 반영한 파일은 쓰지 않으며, 프롬프트를 `<file>.prompts/`에 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.proper_noun_proposals import (  # noqa: E402
    apply_proposal,
    build_user_message,
    card_index,
    item_material,
    known_names,
    lowercase_vocabulary,
    make_groups,
    needs_proposal,
    parse_response,
    recurring_name_parts,
    render_system,
    review,
    seed_curation,
    transliteration_examples,
)
from src.core.games import game_data_dir, game_dir, local_data_dir  # noqa: E402
from src.language_mapping import get_language_name  # noqa: E402

MODEL = "claude-opus-5-5"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    data = local_data_dir("ahlcg")
    ap.add_argument("--lang", required=True)
    ap.add_argument(
        "--file", type=Path, default=game_data_dir() / "proper_nouns.json", help="큐레이션 파일"
    )
    ap.add_argument(
        "--proper-nouns", type=Path, default=data / "generated/card_pairs/proper_nouns_final.json"
    )
    ap.add_argument("--pairs", type=Path, default=data / "generated/card_pairs/pairs.jsonl")
    ap.add_argument(
        "--groups", default=None, help="쉼표로 구분한 묶음 키만(예 pack:cob,meta:encounter_sets#1)"
    )
    ap.add_argument("--limit-groups", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--review-only",
        action="store_true",
        help="모델을 부르지 않고 생성 결과 검사만 다시 해서 쓴다",
    )
    ap.add_argument("--key-file", type=Path, default=None, help="없으면 ANTHROPIC_API_KEY")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args(argv)

    generated = json.loads(args.proper_nouns.read_text(encoding="utf-8"))
    existing = json.loads(args.file.read_text(encoding="utf-8")) if args.file.exists() else []
    items = seed_curation(generated, existing, args.lang)
    pairs = [
        json.loads(line)
        for line in args.pairs.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    cards = card_index(pairs)
    known = known_names(generated, args.lang)
    parts = recurring_name_parts(known, lowercase_vocabulary(pairs))
    lang_name = get_language_name(args.lang)
    system = render_system(game_dir() / "profile.json",
                           transliteration_examples(generated, args.lang), parts, lang_name)  # fmt: skip
    wanted = set(args.groups.split(",")) if args.groups else None
    groups = [(k, xs) for k, xs in make_groups([x for x in items if needs_proposal(x, args.lang)])
              if wanted is None or k in wanted][: args.limit_groups]  # fmt: skip
    print(f"큐레이션 파일 {len(items)}개(새로 더한 것 {len(items) - len(existing)}), "
          f"대상 묶음 {len(groups)}개 / 이름 {sum(len(xs) for _, xs in groups)}개")  # fmt: skip

    named: dict[str, dict[str, str]] = {}  # 묶음 키(# 앞) → 이미 정한 이름

    def user_of(key, xs):
        prior = named.get(key.split("#")[0])
        return build_user_message(
            key, [item_material(x, cards, known, parts) for x in xs], lang_name, prior
        )

    def run_review() -> None:
        mats = {x["id"]: item_material(x, cards, known, parts) for x in items}
        lowered = review(items, args.lang, mats, known)
        args.file.write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        flagged = sum(
            "review" in (x["metadata"].get("generated", {}).get(args.lang) or {}) for x in items
        )
        print(f"검사: 표시 {flagged}개, 이번에 확실 → 모호 {lowered}개")

    if args.review_only:
        run_review()
        return 0

    if args.dry_run:
        pdir = args.file.with_suffix(".prompts")
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "_system.txt").write_text(system, encoding="utf-8")
        for key, xs in groups:
            (pdir / f"{key.replace(':', '_').replace('#', '_')}.txt").write_text(
                user_of(key, xs), encoding="utf-8"
            )
        print(f"프롬프트: {pdir}")
        return 0

    key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
    client = anthropic.Anthropic(api_key=key, timeout=900)
    pos = {x["id"]: i for i, x in enumerate(items)}

    def ask(gkey: str, xs: list) -> tuple[dict, list[str], str, object]:
        r = client.beta.messages.create(
            model=args.model, max_tokens=32000, betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_of(gkey, xs)}],
        )  # fmt: skip
        if r.stop_reason == "refusal":
            raise RuntimeError(f"거절됨: {gkey}")
        if r.stop_reason == "max_tokens":
            raise RuntimeError(f"출력이 잘렸다: {gkey}")
        props, missing = parse_response("".join(b.text for b in r.content if b.type == "text"),
                                        [x["source_text"] for x in xs])  # fmt: skip
        return props, missing, r.model, r.usage

    for n, (gkey, xs) in enumerate(groups, 1):
        props, missing, model, u = ask(gkey, xs)
        if missing:  # 답에서 빠진 이름만 한 번 더 묻는다
            print(f"  빠진 이름 {missing}: 다시 묻는다", flush=True)
            more, missing, _, _ = ask(gkey, [x for x in xs if x["source_text"] in missing])
            props.update(more)
            if missing:
                raise RuntimeError(f"두 번 물어도 답에 없는 이름: {missing}")
        named.setdefault(gkey.split("#")[0], {}).update({k: v["best"] for k, v in props.items()})
        for x in xs:
            items[pos[x["id"]]] = apply_proposal(
                items[pos[x["id"]]], args.lang, props[x["source_text"]], model
            )
        args.file.write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        sure = sum(p["confidence"] == "certain" for p in props.values())
        print(f"[{n}/{len(groups)}] {gkey}: {len(xs)}개, 확실 {sure} / 모호 {len(xs) - sure}  "
              f"(캐시 읽기 {u.cache_read_input_tokens or 0}, 쓰기 {u.cache_creation_input_tokens or 0}, "
              f"입력 {u.input_tokens}, 출력 {u.output_tokens})", flush=True)  # fmt: skip
    run_review()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

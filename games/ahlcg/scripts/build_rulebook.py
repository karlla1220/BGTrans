"""규칙 참조 안내서를 마크다운으로 만든다(영어는 최신 ArkhamDB, 대상 언어는 한국어판 허브).

    uv run python games/ahlcg/scripts/build_rulebook.py --lang ko [--web DIR] [--hub DIR] [--out DIR]

- 영어: `--web`(기본 `$DATA/external/arkhamdb-web`)의 `rules.html`(arkhamdb.com/rules)
- 대상 언어: `--hub`(기본 `$DATA/external/arkhamfiles.github.io`)의 `raw/rule_reference.html`
- 변환: `games.ahlcg.adapters.rulebook_md.rules_markdown`
- 출력 `--out`(기본 `$DATA/generated/rulebook/`): `Rule_Reference_en.md`, `Rule_Reference_<lang>.md`, `manifest.json`.
  `games/ahlcg/scripts/build_game_terms.py`(대상 언어 규칙 문장)와 `games/ahlcg/scripts/propose_term_translations.py`(영어 규칙)가 읽는다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.rulebook_md import rules_markdown  # noqa: E402
from src.core.games import local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--web", type=Path, default=data / "external/arkhamdb-web")
    ap.add_argument("--hub", type=Path, default=data / "external/arkhamfiles.github.io")
    ap.add_argument("--out", type=Path, default=data / "generated/rulebook")
    args = ap.parse_args(argv)

    sources = {"en": args.web / "rules.html", args.lang: args.hub / "raw/rule_reference.html"}
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for lang, src in sources.items():
        md = rules_markdown(src.read_text(encoding="utf-8"))
        (args.out / f"Rule_Reference_{lang}.md").write_text(md, encoding="utf-8")
        outputs[lang] = {
            "lines": md.count("\n"),
            "headings": sum(1 for x in md.split("\n") if x.startswith("#")),
        }
    write_manifest(args.out, script="games/ahlcg/scripts/build_rulebook.py", args=vars(args), inputs=list(sources.values()),
                   outputs=outputs)  # fmt: skip
    print(f"완료: {args.out} {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

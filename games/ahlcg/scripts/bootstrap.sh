#!/usr/bin/env bash
# 외부 원본 받기부터 공용 DB 적재까지 한 번에 돈다(docs/QUICKSTART.md 2절).
#
#   games/ahlcg/scripts/bootstrap.sh [대상 언어, 기본 ko]
#   PROPOSE=1 games/ahlcg/scripts/bootstrap.sh   # 번역 없는 특성·키워드·고유명사 후보도 만든다(ANTHROPIC_API_KEY, 비용 큼)
#
# 필요: 인코더 서버 두 개(BGTRANS_DENSE_URL, BGTRANS_LATE_URL). 결과는 $BGTRANS_DATA_DIR/ahlcg(기본 ~/.local/share/bgtrans/ahlcg).
# 규칙서(영어)·규칙 짝·카드 문구 짝은 한국어판 허브를 원본으로 하므로 대상 언어와 상관없이 늘 만든다(다른 언어 DB에는 한국어 행이 들어가지 않는다).
# 저장소 games/ahlcg/data/overlays/(비공식 번역)와 rulebooks/(비공식 규칙서)는 자동으로 읽힌다.
# 후보를 만든 뒤 사람이 확정하고(`python -m src.data_generation.keywords curate --lang <언어> --file games/ahlcg/data/<파일>`)
# 벡터와 DB 단계(맨 아래 네 줄)를 다시 돌린다.
set -euo pipefail
cd "$(dirname "$0")/../../.."
TGT="${1:-ko}"
export BGTRANS_GAME=ahlcg  # 게임 공통 스크립트(scripts/)도 이 게임의 데이터 폴더를 쓴다
run() { echo "== $*"; uv run python "$@"; }

run games/ahlcg/scripts/fetch_sources.py
run games/ahlcg/scripts/build_card_pairs.py --update-curation --alias arkhamcards:vi=vn  # ArkhamCards vi = ArkhamDB vn(베트남어)
run games/ahlcg/scripts/build_rulebook.py --lang ko
run games/ahlcg/scripts/build_game_terms.py --lang "$TGT"
run games/ahlcg/scripts/build_rule_pairs.py --lang ko
run games/ahlcg/scripts/build_card_text_pairs.py --lang ko

if [[ "${PROPOSE:-0}" == 1 ]]; then
  run games/ahlcg/scripts/propose_term_translations.py --lang "$TGT" --kind trait --file games/ahlcg/data/traits.json
  run games/ahlcg/scripts/propose_term_translations.py --lang "$TGT" --kind keyword --file games/ahlcg/data/ability_keywords.json
  run games/ahlcg/scripts/propose_proper_noun_translations.py --lang "$TGT"
fi

run scripts/build_term_tokens.py --lang "$TGT"
run scripts/build_term_desc_dense.py --lang "$TGT"
run scripts/build_tm_dense.py
run scripts/build_lancedb.py --lang "$TGT"
run games/ahlcg/scripts/curation_report.py --lang "$TGT"  # 대치되지 않는 용어(공식 번역 갈림·없음)와 다음 할 일

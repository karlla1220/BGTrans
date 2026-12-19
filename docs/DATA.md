# 데이터 관리

데이터는 "누가 만들었고 다시 만들 수 있는가"로 나눕니다. `$DATA`는 게임별 로컬 데이터 `$BGTRANS_DATA_DIR/<game>`(기본 `~/.local/share/bgtrans/ahlcg`)입니다. 게임은 `BGTRANS_GAME`(기본 `ahlcg`, 설정 `game`)으로 고르고, 게임마다 원본·생성물·DB가 따로 쌓입니다(`src.core.games.local_data_dir`). 처음부터 만드는 순서는 `docs/QUICKSTART.md` 2절, 원본과 이용 조건은 `docs/SOURCES.md`에 있습니다.

| 곳 | 무엇 | 누가 고치나 | 버전 관리 |
|---|---|---|---|
| 저장소 `games/<game>/data/` | 사람이 정한 것: 수동 용어집(`game_terms_manual.json`, `game_terms_overrides.json`, `game_terms_base.json`), 능력 키워드(`ability_keywords.json`), 고유명사 큐레이션(`proper_nouns.json`), 특성 확정값(`traits_curated.json`), 문형·키워드 형태 사양(`statement_patterns.json`, `keyword_forms.json`), TM 표기 고침. 비공식 번역 취합(`overlays/*.jsonl`, `rulebooks/`) | 사람, 그리고 확정값을 보존하는 병합만 하는 도구 | git |
| 같은 폴더, git 제외 | 공식 번역이 들어간 것: 특성 큐레이션 `traits.json`(`traits_curated.json` + 카드 데이터), 공식 번역 짝 `official_tm/`, 공식 표현을 옮겨 쓴 손 예문 `translation_memory_manual.json`(없으면 건너뜀) | 스크립트가 만들고 사람이 큐레이션 | 로컬. 모양은 `games/<game>/data/examples/` |
| `$DATA/external/<원본>` | 외부에서 받은 원본(`games/ahlcg/scripts/fetch_sources.py`) | 받기만 한다. 고치지 않는다 | `$DATA/external/MANIFEST.json`에 주소와 커밋 |
| `$DATA/generated/<이름>/` | 코드로 다시 만들 수 있는 것(짝, TM, 고유명사 후보, 용어, 벡터) | 스크립트만. 손으로 고치지 않는다 | 디렉터리마다 `manifest.json`(스크립트, git 커밋, 입력과 그 판, 인자, 시각) |
| `$DATA/raw/` | (선택) 검색 평가 사본. 없으면 평가 테이블과 평가 문장 제외를 건너뛴다 | 고치지 않는다 | |
| `$DATA/lancedb/<lang>` | 공용 DB. `scripts/build_lancedb.py`만 쓴다 | | 적재 때 `MANIFEST.json` |

## 흐름

`external/` → `build_card_pairs.py` → `generated/card_pairs/`(짝, 카드 TM, 고유명사 후보) + `traits.json` →
(번역 없는 용어) `propose_*_translations.py` → 큐레이션 파일에 후보 병합 →
사람이 `python -m src.data_generation.keywords curate --lang <언어> --file games/ahlcg/data/<파일>`로 확정 →
벡터(`build_term_tokens.py`, `build_term_desc_dense.py`, `build_tm_dense.py`) → `build_lancedb.py`.

## 단계별

- **카드 데이터**: `games/ahlcg/scripts/build_card_pairs.py --update-curation` → `$DATA/generated/card_pairs/`(짝, TM, 고유명사). 저장소 `overlays/*.jsonl`의 비공식 번역을 공식 번역이 없는 칸에만 채운다. 특성은 `games/ahlcg/data/traits.json`에 병합한다(없으면 `traits_curated.json`에서 시작한다, 확정값은 그대로).
- **공개 저장소에 특성 확정값 올리기**: `games/ahlcg/scripts/export_public_curation.py` → `traits_curated.json`(공식 번역 문자열과 득표를 뺀 확정값).
- **규칙서**: `games/ahlcg/scripts/build_rulebook.py --lang ko` → `$DATA/generated/rulebook/Rule_Reference_{en,ko}.md`(영어는 ArkhamDB `/rules`, 한국어는 허브). `build_game_terms.py`와 `propose_term_translations.py`가 읽는다.
- **게임 용어**: `games/ahlcg/scripts/build_game_terms.py --lang ko` → `$DATA/generated/game_terms/<lang>/`. 수동 용어집 + 사람 결정분 + 보강 기반(`game_terms_base.json`)에 TM 실제 예문과 대상 언어 규칙 문장을 붙인다.
- **규칙·FAQ 짝**: `games/ahlcg/scripts/build_rule_pairs.py --lang ko` → `games/ahlcg/data/official_tm/rule_pairs/`(git 제외). 영어 ArkhamDB 규칙·FAQ와 한국어판 허브를 Dense 유사도로 정렬한다. 규칙 참조와 규칙 보충 해설 짝은 TM에 넣고, FAQ 질의응답 전체는 넣지 않는다(옛 카드 이름·용어가 많다).
- **카드 문구 짝**: `games/ahlcg/scripts/build_card_text_pairs.py --lang ko` → `games/ahlcg/data/official_tm/card_text/`(git 제외). 허브에 인용된 공식 카드 문구(정오표 개정 문구, FAQ 인용, 허브 카드 목록) ↔ 현재 ArkhamDB 영어. 조우·시나리오 카드의 공식 번역을 볼 수 있는 유일한 공개 창구다.
- **제품 TM**(`src/store/product_tm.py`): 카드 TM + 규칙 짝 + 카드 문구 짝 + `translation_memory_manual.json`, 그 뒤 언어별 표기 고침 `tm_term_fixes.json`(외부 원본은 그대로 두고, 아무 행도 안 바꾸는 고침은 빌드를 멈춘다).
- **검색 벡터**: `scripts/build_term_tokens.py --lang ko`(용어 토큰 + 점수 보정값, 용어집이나 큐레이션이 바뀌면 다시), `scripts/build_term_desc_dense.py --lang ko`(게임 용어 규칙 설명), `scripts/build_tm_dense.py`(TM 청크, 지난 출력을 재사용해 새 청크만 인코딩).
- **공용 DB**: `scripts/build_lancedb.py --lang ko`.
- **후보 생성**: `games/ahlcg/scripts/propose_term_translations.py`(특성, 능력 키워드), `games/ahlcg/scripts/propose_proper_noun_translations.py`(고유명사 → `proper_nouns.json`). `ANTHROPIC_API_KEY`가 필요하고 항목이 많아 비용이 크다.
- **큐레이션 형식**: 목록이면 첫 원소가 고른 값, 마지막 원소가 `__CURATED__` 표지. 그냥 문자열은 확정된 공식 번역이다. 전처리와 용어집은 확정값만 쓴다. 자세한 흐름은 `docs/CURATION.md`.

## 규칙

- **쓰기**: 스크립트는 `--out`(또는 정해진 `generated/<이름>/`)에만 쓴다. `games/<game>/data/` 파일을 고치는 도구는 확정값(`__CURATED__`)을 지우거나 바꾸지 않는다. 판은 git과 `manifest.json`이 구분한다.
- **스크립트**: 실행 진입점은 `scripts/`(게임 공통)와 `games/<game>/scripts/`(게임 전용). argparse로 경로를 받고 기본값은 `$DATA` 기준. 로직은 `src/`와 `games/<game>/adapters/`.
- **언어 무관**: 데이터 코드에 특정 언어 코드를 박지 않는다. 대상 언어는 인자로 받는다.
- **비밀**: 키는 저장소와 `$DATA`에 두지 않는다. 환경 변수나 `--key-file`로 받는다.
- **기반 자료와 번역 파이프라인은 별개다**: `src/data_generation/`(용어 후보 생성 포함)은 `src/translation/`과 그 프롬프트를 쓰지 않는다. 공유하는 것은 게임 프로필(`games/<game>/profile.json`)뿐이다.

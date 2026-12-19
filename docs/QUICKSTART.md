# BGTrans 빠른 시작

설치부터 데이터 구축, 번역 실행까지의 순서입니다. 구조와 설계 근거는 `docs/DESIGN.md`, 데이터 관리 규칙은 `docs/DATA.md`, 원본과 이용 조건은 `docs/SOURCES.md`에 있습니다.

## 1. 준비

- Python 3.12 이상, [uv](https://docs.astral.sh/uv/).
- 설치: `uv sync`. 가상환경 안(`source .venv/bin/activate`)에서는 `ruff`, `pytest`를 바로 쓸 수 있습니다.
- 데이터 위치 `$DATA` = `$BGTRANS_DATA_DIR/<game>`(기본 `~/.local/share/bgtrans/ahlcg`). 게임은 `BGTRANS_GAME`(기본 `ahlcg`)으로 고릅니다.

| 경로 | 내용 |
|---|---|
| `$DATA/lancedb` | 공용 DB(번역할 때 읽음) |
| `$DATA/generated/` | 스크립트가 만든 중간 자료(카드 짝, 게임 용어, 벡터) |
| `$DATA/external/` | 외부 원본(ArkhamDB, ArkhamCards, 한국어판 허브, ArkhamDB 규칙·FAQ 페이지). `MANIFEST.json`에 주소와 커밋 |
| `$DATA/raw/` | (선택) 검색 평가 사본. 없어도 된다 |

### 검색 서버

DB를 만들 때와 번역하는 동안 두 인코더 서버가 떠 있어야 합니다. 내려가 있으면 검색이 오류로 멈춥니다. 주소는 환경 변수로 줍니다.

| 설정 | 환경 변수 | 기본값 | 용도 |
|---|---|---|---|
| `retrieval.late_interaction_url` | `BGTRANS_LATE_URL` | `http://localhost:8113` | Vultron, 용어 토큰 벡터 |
| `retrieval.dense_url` | `BGTRANS_DENSE_URL` | `http://localhost:8107` | Nemotron-Embed, TM·규칙 설명 Dense |

모델, 하드웨어, 띄우는 방법(`serving/`), 확인 명령, API 형식은 `docs/SETUP.md` 1절에 있습니다.

### LLM 키

사전 설정별 모델, 거절 대체, 후보 생성 모델, 새 사전 설정 만들기는 `docs/SETUP.md` 2절에 있습니다.

키는 환경 변수로 줍니다. BGTrans는 `.env` 파일을 직접 읽지 않으므로, 저장소 루트의 `.env`(gitignore, 권한 600)에 두고 `set -a; source .env; set +a`로 불러옵니다(변수 목록은 `.env.example`). 키를 커밋하거나 `$DATA`에 두지 않습니다.

| 사전 설정 | 키 | 모델 |
|---|---|---|
| `llm=anthropic`(기본) | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL`(기본 `anthropic/claude-sonnet-5-5`) |
| `llm=gemini` | `GEMINI_API_KEY` | `GEMINI_MODEL`(기본 `gemini/gemini-3.8-flash`) |
| `llm=openrouter` | `OPENROUTER_API_KEY` | 설정 파일 |
| `llm=qwen_vllm`, `qwen_vllm_nothink` | `VLLM_API_KEY` | `VLLM_MODEL`, `VLLM_BASE_URL` |
| `llm=lm_studio` | `LM_STUDIO_API_KEY` | `LM_STUDIO_MODEL`, `LM_STUDIO_BASE_URL` |

`GEMINI_API_KEY`는 어느 사전 설정이든 필요합니다. Tier 2 지침 선택(Gemini Decision 2)과 거절 대체 모델이 씁니다.

**무료 키 하나로 시작하기.** [AI Studio](https://aistudio.google.com/api-keys)에서 결제 등록 없이 만든 키는 무료 등급입니다. 이 도구가 쓰는 Gemini 모델(번역 `gemini-3.8-flash`, 거절 대체 `gemini-4-hydrogen`, 지침 선택 Decision 2)이 모두 무료 등급에 있으므로 `llm=gemini`로 처음부터 끝까지 돌 수 있습니다. 다른 무료 모델은 `GEMINI_MODEL=gemini/<모델>`로 바꿉니다(예: `gemini-3.5-flash-lite`).
- 무료 등급에 보낸 입력과 응답은 Google이 제품 개선에 씁니다([약관](https://aistudio.google.com/docs/terms)).
- 한도는 키가 아니라 프로젝트 단위입니다. Decision 2는 분당 200회·하루 10,000회(항목마다 1회)이고, 번역 모델의 무료 한도는 [AI Studio 한도 화면](https://aistudio.google.com/rate-limit)에서 봅니다. 사이클 하나를 통째로 돌리기 전에 확인하세요.

## 2. 데이터 구축

저장소에는 공식 번역에서 만든 자료가 없습니다. 외부 원본을 받아 공용 DB까지 만듭니다(인코더 서버 필요, 처음에는 TM 청크 인코딩에 시간이 걸립니다).

```bash
games/ahlcg/scripts/bootstrap.sh            # 받기 → 카드 짝 → 규칙서 → 게임 용어 → 공식 짝 → 벡터 → DB
PROPOSE=1 games/ahlcg/scripts/bootstrap.sh  # 번역 없는 특성·키워드·고유명사 후보도 만든다(ANTHROPIC_API_KEY, 비용 큼)
```

단계를 따로 돌릴 때(모든 스크립트는 `--help`로 인자를 봅니다):

```bash
# 외부 원본 → $DATA/external/ (git 저장소 3개 + ArkhamDB 규칙·FAQ 페이지)
uv run python games/ahlcg/scripts/fetch_sources.py

# 카드·캠페인 짝, 카드 TM, 고유명사 → $DATA/generated/card_pairs/, 특성 큐레이션 파일 games/ahlcg/data/traits.json
uv run python games/ahlcg/scripts/build_card_pairs.py --update-curation --alias arkhamcards:vi=vn  # 베트남어 코드를 ArkhamDB(vn)에 맞춘다

# 규칙서 md(영어 ArkhamDB, 한국어 허브) → $DATA/generated/rulebook/
uv run python games/ahlcg/scripts/build_rulebook.py --lang ko

# 게임 용어 → $DATA/generated/game_terms/
uv run python games/ahlcg/scripts/build_game_terms.py --lang ko

# 공식 번역 짝 → games/ahlcg/data/official_tm/ (git 제외, Dense 서버 필요)
uv run python games/ahlcg/scripts/build_rule_pairs.py --lang ko
uv run python games/ahlcg/scripts/build_card_text_pairs.py --lang ko

# 벡터(서버 필요)
uv run python scripts/build_term_tokens.py --lang ko      # 용어 토큰 + 점수 보정값
uv run python scripts/build_term_desc_dense.py --lang ko  # 게임 용어 규칙 설명
uv run python scripts/build_tm_dense.py                   # TM 청크(새 청크만 인코딩)

# 공용 DB 적재(공용 테이블을 쓰는 유일한 스크립트)
uv run python scripts/build_lancedb.py --lang ko
```

- 용어집이 바뀌면(큐레이션 포함) `build_term_tokens.py`와 `build_term_desc_dense.py`를 다시 돌린 뒤 `build_lancedb.py`를 돌립니다.
- TM이 바뀌면(`official_tm/`, `translation_memory_manual.json` 포함) `build_tm_dense.py` 뒤에 `build_lancedb.py`를 돌립니다.
- 만들어진 파일의 모양은 `games/ahlcg/data/examples/`와 비교합니다.

### 번역이 없는 용어 채우기

`bootstrap.sh`는 마지막에 대상 언어의 큐레이션 상태를 보여 줍니다(`games/ahlcg/scripts/curation_report.py --lang ko`, LLM 호출 없음). 특성·능력 키워드·고유명사를 확정, 공식 갈림(공식 번역이 여럿이라 사람이 골라야 함), 후보만, 번역 없음으로 세고, 고유명사 중 공식 번역이 조우 세트·팩마다 달라 범위별 번역을 쓰는 수와, 같은 범위 안에서도 갈려 다수결로 고른 것(득표와 함께)을 보입니다. 범위를 나누는 기준은 `games/ahlcg/profile.json`의 `term_scope`입니다(`docs/DESIGN.md`). 확정 안 된 용어는 번역 때 대치되지 않고 모델이 옮깁니다.

```bash
uv run python games/ahlcg/scripts/propose_term_translations.py --lang ko --kind trait --file games/ahlcg/data/traits.json               # 특성 후보
uv run python games/ahlcg/scripts/propose_term_translations.py --lang ko --kind keyword --file games/ahlcg/data/ability_keywords.json   # 능력 키워드 후보
uv run python games/ahlcg/scripts/propose_proper_noun_translations.py --lang ko                                            # 고유명사 후보 → games/ahlcg/data/proper_nouns.json
python -m src.data_generation.keywords curate --lang ko [--file games/ahlcg/data/<파일>] [--approve-certain]
```

큐레이션 형식과 흐름은 `docs/CURATION.md`에 있습니다.

## 3. 번역 실행

```bash
# 한 문장
uv run bgtrans llm=anthropic cli=quick 'cli.input="[action] Investigate. You get +2 [intellect] for this investigation."' cli.reference=rules

# 파일 → JSONL (이어 하기 기본 켜짐)
uv run bgtrans llm=anthropic cli=translate cli.input=test_source/test_card.json [cli.dataset_type=cards] [cli.output_jsonl=PATH]

# JSONL → 번역된 파일 (기본 translated/)
uv run bgtrans cli=apply cli.jsonl_path=PATH [cli.output_dir=DIR]

# 둘 다
uv run bgtrans llm=anthropic cli=full cli.input=test_source/test_card.json [cli.output_dir=DIR]
```

- `cli.reference`(텍스트 종류): `rules`, `flavor`, `story`, `name`.
- `cli.dataset_type`: `cards`, `story`, `locale`(생략하면 추론).
- JSONL 형식, 이어 하기, 다시 적용하기는 `docs/JSONL_WORKFLOW.md`에 있습니다.

사이클 하나의 공식 번역 없는 카드 칸을 번역하고 내보내기(`games/ahlcg/scripts/`, 각 파일 머리말에 옵션):

```bash
uv run python games/ahlcg/scripts/prepare_card_batch.py --cycle tfa --lang ko          # 조우 세트·팩별 입력 파일
uv run bgtrans llm=anthropic cli=translate cli.input=$DATA/card_translation/ko/tfa/input cli.output_dir=OUT  # 폴더째, 문서 순서대로
uv run python games/ahlcg/scripts/export_arkhamdb_translations.py --lang ko --results OUT  # ArkhamDB 번역 형식
uv run python games/ahlcg/scripts/export_card_overrides.py --results OUT --out ko.json     # ArkhamHorror 덮어쓰기 형식
```

## 4. 설정 (Hydra)

```
config/
├── config.yaml        기본 묶음(defaults)과 공통 변수(common.*: 모델 이름·키·주소를 환경 변수에서)
├── llm/               번역 모델 사전 설정(translate). Tier 2 조각 선택은 config.yaml의 selector(Gemini Decision 2)
├── rag/default.yaml   store.uri(공용 DB), retrieval.*_url(인코더 서버)
├── paths/default.yaml data_dir, generated_dir, templates_dir, output_dir, log_dir
├── cache/default.yaml 번역 결과 메모리 캐시(LRU size, ttl)
├── logging/default.yaml
└── cli/               quick, translate, apply, full
```

- 명령줄 인자는 모두 Hydra 덮어쓰기입니다: `llm=anthropic`, `cache.pipeline.size=0`, `cli.resume=false`.
- 코드에서 설정을 쓸 때는 `get_settings()`를 부릅니다. CLI 밖(스크립트, 노트북, 테스트)에서는 먼저 초기화합니다.

  ```python
  from src.config.settings import init_settings_with_defaults, get_settings
  init_settings_with_defaults(overrides=["llm=anthropic"])
  settings = get_settings()
  ```

- 새 LLM 사전 설정은 `config/llm/`의 기존 파일을 본떠 `# @package _global_` 아래에 `llm.translate`(model_id, api_key, base_url, temperature, max_tokens)를 둡니다. `base_url`이 있으면 OpenAI 호환 연결, 모델 ID가 `anthropic/`·`claude-`로 시작하면 Anthropic, `gemini/`·`gemini-`면 Gemini, 나머지는 OpenAI로 만들어집니다(`src/services/agent_factory.py`).
- 검색 세부값(풀 문턱, TM 몫, 관련 규칙 개수)은 Hydra가 아니라 `RetrieveSettings`(`src/retrieval/retrieve.py`)에 있습니다. 값과 근거는 `docs/DESIGN.md` 4절.

## 5. 테스트와 린트

```bash
uv run python -m pytest -q   # 단위 테스트는 작은 가짜 LanceDB로 돈다(서버·키 불필요)
uv run ruff check .
uv run ruff format <바꾼 파일>
```

## 6. 문제 해결

| 증상 | 원인과 조치 |
|---|---|
| `ModuleNotFoundError` | `uv run ...`으로 실행하거나 `.venv`를 켭니다 |
| 검색 단계에서 연결 오류, `MissingQueryVectors` | 인코더 서버가 내려가 있습니다. `BGTRANS_DENSE_URL`, `BGTRANS_LATE_URL`을 확인합니다 |
| `build_lancedb.py`가 용어 수가 맞지 않는다며 멈춤 | 용어집이 바뀐 뒤 `build_term_tokens.py`·`build_term_desc_dense.py`를 다시 돌리지 않았습니다 |
| 고유명사·특성이 대치되지 않음 / `FileNotFoundError` | `$DATA/generated/card_pairs/proper_nouns_final.json` 또는 `games/ahlcg/data/traits.json`이 없습니다. `build_card_pairs.py --update-curation`을 돌립니다 |
| Anthropic `temperature`·`tool_choice` 오류 | Claude 5 계열은 둘 다 거부합니다. `llm=anthropic` 사전 설정(기본값)을 그대로 씁니다(`temperature: null`, 도구 출력은 모델 프로필이 맞춤) |
| `invalid x-api-key` | 키 환경 변수가 비었거나 기본값(`test-api-key`)입니다 |

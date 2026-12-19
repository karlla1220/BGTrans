# BGTrans 설계

번역 파이프라인, 검색, 프롬프트 조립의 구조와 각 결정의 근거를 적습니다. 설치와 명령은 `docs/QUICKSTART.md`, 데이터 관리 규칙은 `docs/DATA.md`에 있습니다. 본문에 나오는 `experiments/` 경로는 개발 저장소의 실험 코드로, 공개 저장소에는 넣지 않았습니다(결론과 수치는 여기 적습니다).

2026-12-02 기준입니다. 2026-11 이전 구조(DSPy 모듈, Qdrant, FastEmbed, SPLADE, GEPA 최적화)는 모두 지웠고 git 기록에만 있습니다.

## 1. 전체 흐름

```
원본 파일 → Loader → TranslationItem들 → BatchTranslator ─┐
                                                          ▼
   TranslationPipeline (항목 하나)
     1 전처리     아이콘 → [ICON_N], 능력 키워드·고유명사(<<…>>)·[[특성]]을 확정 번역으로
     2 검색       대치 전 영어 원문으로 Retriever.retrieve → RAGContext
                  (게임 용어, 키워드, 고유명사, TM, 관련 규칙)
     3 Tier 1     원문·검색 결과에서 결정적으로 켜는 조각 판별
     4 Tier 2     조각 질문을 Gemini Decision 2에 묻고 코드 규칙으로 상황 조각 선택(이름·짧은 문장은 호출 없이 통과)
     5 조립       Core + Tier 1 + Tier 2 → 시스템/사용자 프롬프트
     6 번역       pydantic-ai 번역 에이전트 + 출력 검증(ModelRetry)
     7 후처리     아이콘 복원, 고유명사 표지 제거
                                                          ▼
   ResultStore (JSONL, 항목 id로 이어 하기) → Rebuilder → 번역된 파일
```

- 진입점: `main.py` → `src/cli/commands.py`. 조립: `src/translation/factory.py`(`build_retriever`, `build_translation_pipeline`).
- 파이프라인 안에 번역 결과 메모리 캐시(LRU, `cache.pipeline.size`)가 있습니다. 평가처럼 정답 TM을 뺄 때(`exclude_tm_id`)는 캐시를 쓰지 않습니다.
- Tier 2 선택은 LLM이 아니라 예/아니오 확률 모델(Gemini Decision 2)과 코드 규칙으로 합니다(5.3절).

## 2. 설계 원칙

- **단일 책임, 최소 추상화.** 클래스와 함수는 한 가지 일만 합니다. 필요 없는 층을 만들지 않습니다.
- **Fail fast.** 넓은 예외 처리(`except Exception`)를 쓰지 않습니다. 데이터 파일이 없거나, 질의 벡터가 없거나, 인코더 서버가 내려가 있으면 오류로 멈춥니다. 다른 방식으로 조용히 바꾸지 않습니다.
- **데이터 클래스는 데이터만.** `RAGContext`, `RAGEntry`, `TranslationResult`에는 로직을 두지 않습니다. 포매팅은 별도 함수가 합니다.
- **생성자는 초기화만.** 읽기(I/O)는 `open_retriever` 같은 함수가 한 번 하고, `Retriever`는 읽은 것을 담기만 합니다.
- **순수 함수 우선.** `src/retrieval/`의 대부분은 테이블과 배열을 인자로 받는 순수 함수입니다. 단위 테스트는 작은 가짜 LanceDB로 끝까지 돌립니다.
- **호출 여부는 상위에서.** 파이프라인이 단계를 부를지 정하고, 단계는 무엇을 할지만 압니다(예: 이름·짧은 문장이면 Tier 2 선택을 하지 않음). 텍스트 종류는 LLM으로 분류하지 않고 로더가 준 `text_type`(또는 `hint_type`)을 정규화해 씁니다.
- **재현율 우선.** 번역 프롬프트에 필요한 용어·예문이 빠지면 안 되고, 남는 것은 괜찮습니다. 다만 남는 것이 번역을 끌고 가면(오염) 줄입니다.
- **언어 무관.** 데이터와 검색 코드는 대상 언어를 인자로 받습니다. 원문은 항상 영어이고, 대상 언어 쪽 형태소 분석은 하지 않습니다.

## 3. 공용 DB

- 위치: `$BGTRANS_DATA_DIR/<game>/lancedb/<lang>`(기본 `~/.local/share/bgtrans/ahlcg/lancedb/ko`). 설정 `store.uri`가 이 절대경로로 풀리므로 워크트리마다 설정할 것이 없습니다.
- 쓰기는 `scripts/build_lancedb.py` 하나만 합니다. 새 인코딩·LLM·네트워크 호출 없이 `games/ahlcg/data/`, `$DATA/generated/`, `$DATA/raw/`를 읽어 적재하고 `$DATA/MANIFEST.json`을 씁니다.
- LanceDB를 고른 이유: 프로세스 잠금이 없어 워크트리 여러 개가 같은 DB를 읽고, BM25 전문 검색과 SQL 필터가 내장돼 있으며, 테이블 버전이 남아 실험을 같은 상태로 다시 돌릴 수 있습니다.

### 3.1 테이블 (행 수는 2026-12-05 적재)

| 테이블 | 행 | 열 | 만드는 곳 |
|---|---|---|---|
| `glossary` | 6,486 (고유명사 5,808, 키워드 407, 게임 용어 271) | id, cls, source_text, variants, lemma_key, lemma_key_suffix, is_template, translations, definition, example_en, example_ko, metadata | `src/store/product_glossary.py`(확정 번역이 있는 용어만) |
| `glossary_tokens` | 6,486 | id, tokens(Vultron 질의 경로, 끝 패딩 10개 제외), score_mu, score_sd | `scripts/build_term_tokens.py` |
| `glossary_desc` | 271 | id, vector(게임 용어 규칙 설명의 Nemotron 문서 쪽 벡터) | `scripts/build_term_desc_dense.py` |
| `tm` | 24,193 (대상 언어 번역이 있는 행, 특성 칸 제외) | id, source_text, source_lemma(전문 검색 색인), ko, translations, pn_ids, kw_ids, gt_ids, pattern_ids, source_key, code, pack_code, type_code, line_index, length_core_words, is_eval_query | `src/store/product_tm.py`(카드 TM + 규칙 짝 + 공식 카드 문구 + 손으로 쓴 예문) |
| `tm_chunks` | 61,876 | tm_id, chunk_idx, chunk_text, vector(Nemotron 문서 쪽, float16) | `scripts/build_tm_dense.py`(지난 출력을 재사용해 새 청크만 인코딩) |
| `eval_queries` | 600 | qid, split, text_en, text_ko, gold, gold_strict | `$DATA/raw/`(3차 검색 평가) |
| `eval_retrieval_snapshot` | 25,200 | qid, config, cls, top | `$DATA/raw/`(3차 실행 목록) |

- `eval_manual20`은 사용자의 수동 선정 20문장 파일이 생기면 적재합니다(9.2절). 지금은 `MANIFEST.json`의 `skipped_tables`에 적혀 있습니다.
- 평가 쿼리와 id 또는 영어 원문이 같은 TM 행은 `is_eval_query`로 표시하고 검색에서 항상 뺍니다.

### 3.2 적재에서 정한 것

- 표제어 키는 Snowball(Porter2) 어간과 3차 접미사 규칙 두 가지입니다. 정규화 함수는 `src/retrieval/normalize.py` 하나를 적재와 질의가 같이 씁니다. 접미사 규칙, spaCy, simplemma, LemmInflect와 비교해 Snowball이 가장 높거나 같았고 모델이 필요 없습니다. 어떤 방식도 사전 매칭 재현율을 0.77~0.92 위로 올리지 못하므로 정규화는 병목이 아닙니다.
- `games/ahlcg/data/game_terms_overrides.json`의 `match_variants`는 사전 매칭에 쓸 표기를 더합니다(예: Engage/Evade/Fight/Move Action을 동사 하나로도, Empty Location을 "empty"로도). investigate·activate는 어간이 investigator·active와 겹쳐 넣지 않았습니다.
- TM의 `pn_ids`, `kw_ids`, `gt_ids`는 대소문자를 구분하는 경계 정규식으로 계산합니다. 대소문자를 무시하면 `hope` 같은 흔한 낱말이 고유명사로 잡힙니다. `pattern_ids`는 `games/ahlcg/data/statement_patterns.json`의 문형 정규식(`src/retrieval/patterns.py`)으로 계산합니다.
- 번역 값이 큐레이션 리스트면 첫 값을 씁니다(마지막 값 `__CURATED__`).
- 용어별 점수 보정값(score_mu, score_sd)은 평가 문장을 뺀 TM 영어 문장 1,500개(시드 0)에 대한 역방향 MaxSim 점수의 평균과 표준편차입니다.
- 용어집이 바뀌면(큐레이션 포함) `build_term_tokens.py`와 `build_term_desc_dense.py`를 다시 돌린 뒤 `build_lancedb.py`를 돌립니다. 순서를 어기면 적재가 멈춥니다.

## 4. 검색

`src/retrieval/retrieve.py`의 `retrieve(text, text_type, metadata, exclude_ids=())`가 `RAGContext`를 돌려줍니다. LLM 호출은 없습니다. 설정은 `RetrieveSettings`에 모여 있고, 아래 값은 그 기본값입니다.

### 4.1 용어 후보 (게임 용어, 키워드, 고유명사)

1. **사전 적중.** E3(템플릿 정규식, `[...]`·`X` 자리 포함)과 E1(표제어 어간 열 최장 일치)을 앞에 둡니다. 더 긴 적중 구간에 완전히 들어가는 짧은 적중은 버립니다. 사전 적중은 개수와 상관없이 모두 넣습니다.
2. **점수 채움.** 남은 자리를 Vultron 역방향 MaxSim(용어의 토큰마다 질의 토큰 중 가장 비슷한 것의 평균)을 용어별 z로 보정한 순위로 채웁니다. 클래스별 문턱과 상한: 키워드 z ≥ 3.0·최대 5, 게임 용어 z ≥ 2.5·최대 10, 고유명사 문턱 없음·최대 5.
3. **포함 관계 정리(`drop_subsumed`).** 점수로 들어온 용어가 사전 적중의 표기 안에 통째로 들어 있으면 뺍니다(문장에 Direct Damage가 있으면 점수로 들어온 Damage를 뺌). 반대 방향(사전 적중을 품은 점수 채움, 예: horror만 있을 때 Direct Horror)은 빼지 않습니다. 시험해 보니 Revelation Abilities·Action Designators 같은 규칙 개념을 함께 잃었습니다.
4. **키워드 표지와 문장 종류.** 원문에 `[[X]]`로 표시된 키워드는 확정 특성으로, 표지 없이 걸린 키워드는 `raw["marked"]=False`로 두고 프롬프트가 조건부로 다룹니다(5.2절). 특성(능력 키워드 제외)은 문장 종류에 따라 거릅니다(`RetrieveSettings.trait_policy`).

   | 문장 종류 | `[[ ]]` 표지 있음 | 표지 없이 대소문자까지 같음 | 그 밖(소문자 보통 낱말, 원문에 없는 점수 후보) |
   |---|---|---|---|
   | rules(목록에 없는 종류 포함) | 확정 | 조건부 | 뺌 |
   | story | 확정 | 뺌 | 뺌 |
   | flavor, name | 뺌 | 뺌 | 뺌 |

   능력 키워드는 전처리가 문맥(`Kw.` 줄, `<b>Kw</b>`, `the Kw keyword`)으로 이미 대치하므로, 대소문자까지 같은 낱말만 조건부로 남기고(flavor·name은 뺌) 소문자 보통 낱말(victory display)과 원문에 없는 점수 후보는 뺍니다. 용어 사전 일치와 특성 판단에서는 아이콘(`[cultist]`, `[elder_thing]`)을 지웁니다(번역 때는 자리표시로 바뀌는데, 지우지 않으면 고유명사 Cultists·Elder Things에 걸렸습니다). TM 검색은 원문 그대로입니다.
5. **플레이버에는 규칙 용어를 넣지 않습니다.** `no_rule_terms_types={"flavor"}`: 게임 용어·관련 규칙·문형 틀을 찾지 않습니다(옛 ES 검색도 뺐습니다). 캠페인(story)은 서술과 지시문이 섞여 있고 메타데이터로 나눌 수 없어 남깁니다.

   근거: 원본(ArkhamDB 카드 본문, ArkhamCards 캠페인)은 특성을 가리킬 때 표지를 붙입니다. 카드 본문에서 표지 없이 진짜 특성을 가리킨 행은 없었고, 캠페인의 표지 없는 '특성 낱말 + 카드 종류' 표본 30건은 모두 카드 이름(Cosmic Emissary enemy 등)이었습니다. 옛 검색(ES, DSPy)도 특성을 규칙문에서만 찾았습니다. 100문장 × 2회 번역에서 416/46/18(이전 410/52/18), 캠페인 대사의 직함 Warden이 '파수꾼'에서 '원장'으로 바뀌었고 표지 있는 특성은 빠지지 않았습니다(`experiments/README.md`).

근거
- 고정 깊이(클래스당 30·30·50)는 재현율은 높지만(3차 test 전체 고유명사/키워드/게임 용어 0.973/0.992/0.998) 프롬프트에 원문과 상관없는 용어가 많았습니다(정밀도 2~5%). 문턱으로 바꾼 뒤 평균 6.3/4.4/7.2개에 test 엄격 라벨 0.982/0.968/0.951입니다. 놓친 정답은 대부분 Location·Investigator 같은 넓은 범주어와 라벨 잡음입니다(`experiments/term_token_level/`).
- 정방향(질의 토큰마다 가장 가까운 용어)은 여러 낱말 용어를 놓쳐 기각했고, 역방향+정방향 RRF는 같은 개수에서 역방향 단독과 같아 쓰지 않습니다.
- 용어 순위에는 Dense를 쓰지 않습니다. 검색 모델 선택 실험에서 Vultron 단독이 EVIE보다 같거나 나았고, 구간 Dense를 RRF로 더해도 게임 용어는 나아지지 않았습니다(`experiments/retrieve_model_choice/`).
- 2단계 구문 일치 필터와 점수 임계값 0.5(옛 구조)는 후보를 문장당 4.8개로 줄여 재현율을 떨어뜨린 원인이라 가져오지 않았습니다. SPLADE와 bge-large Dense는 사용자 결정으로 뺐습니다.
- 인코더를 바꾸면 z 문턱과 관련 규칙 유사도 문턱(4.3절)은 `scripts/calibrate_thresholds.py`로 다시 정합니다. 라벨 없이, 기본 인코더에서 문턱을 넘던 후보 비율(`src/retrieval/calibration_reference.json`, TM 원문 300문장)을 새 인코더에서도 지키는 분위수를 고릅니다.
- 용어집 검색은 벡터 DB 기능을 쓰지 않습니다. 역방향 MaxSim은 LanceDB가 기본 지원하지 않고, 용어 토큰 벡터를 메모리에 올려 numpy로 전부 계산합니다.

### 4.2 TM 예문 (`src/retrieval/tm_lookup.py`)

후보를 넉넉히 모은 뒤, 몫 자리와 일반 자리를 상한을 따로 두고 고릅니다(`experiments/rejected/tm_clause/`).

- **모으기**
  - 문장 단위: 세 경로에서 각 20개(terms: 질의 용어를 가진 TM, 공유 용어 가중합 고유명사 1.0·키워드 0.5·게임 용어 0.25 + BM25 동점 처리 / bm25: TM 전체 전문 검색 / dense: `tm_chunks`, 문서마다 가장 비슷한 청크)를 RRF로 합칩니다.
  - 요소별: 원문 전체에서 걸린 문형·고유명사(요소, 중복 없음)마다 그 요소를 가진 TM의 원문 BM25 상위 5개(배열 필터). 문장 단위 후보에 그 요소가 없어도 몫이 가져갈 후보가 생깁니다.
  - 절별: 질의만 절로 나눠(`query_clauses`: 문장·쌍점·쌍반점·대시, 나열이 아닌 쉼표, 괄호 안은 따로, 세 낱말 이상. 문서 쪽 `tm_chunks`는 그대로) 절마다 Dense 상위 5개와 BM25 상위 5개. 절 벡터는 문장 벡터와 한 번의 Dense 호출로 받습니다. 번역은 절로 나누지 않고 항목마다 한 번에 합니다.
- **몫 자리(최대 6개, `tm_quota_max`, `quota_tm`)**: 요소마다 자기 후보 목록 1위 TM을 직접 가져갑니다. 다른 자리가 고른 TM에 그 요소가 있어도 건너뛰지 않습니다. 두 요소의 1위가 같은 TM이면 TM 하나를 함께 가져갑니다. 몫 TM이 상한을 넘으면 DB에서 드문 요소부터 줍니다. 요소별로 가져간 TM, 몫 상한에 걸린 요소, 후보가 없는 요소는 `RAGContext.tm_report`와 결과 메타데이터 `tm_report`에 남깁니다(조용히 빠지지 않게).
- **일반 자리(최대 14개, `tm_general_max`, `general_tm`)**: 문장 단위 RRF 순 상위 20, 절마다 Dense, 절마다 BM25 목록에서 탐욕 선택합니다. 후보의 이득은 목록마다 1/(60+순위) × 0.5^(그 목록에서 이미 고른 수)의 합이라 한 절에만 몰리지 않고 여러 절로 퍼집니다.
- 특성 칸(`traits`, `back_traits`)은 제품 TM에 넣지 않습니다(`src/store/product_tm.py`). 특성은 전처리 대치가 맡고, 특성 줄(Police. Warden. → 경찰. 파수꾼.)은 쓰임새를 보여 주지 못하면서 같은 낱말이 직함으로 쓰인 문장을 특성 번역으로 끌고 갔습니다(the Warden → 파수꾼).
- 이름 행은 전체에서 1개까지, 같은 영어 원문은 한 번만 넣습니다. `is_eval_query` 행과 `exclude_ids`는 모든 경로에서 뺍니다.
- **근거**: 골든셋 재현율(근거 있는 185지점) 짧은 문장 73.5% → 87.0%(제품 코드로 85.4%), 5문장 문단 41.6% → 69.2%, TM 평균 16.2개(짧은 문장)·19.9개(문단). 같은 총량이면 일반 자리가 넓은 쪽(몫 6 + 일반 14)이 몫 10 + 일반 10보다 낫습니다. 합치는 방식(RRF, 가중 RRF, SRRF, RSF)끼리는 2~3%p 안이라 RRF를 씁니다. Dense 코사인으로 절 커버리지를 채우는 리랭킹은 RRF보다 낮았습니다.
- 개수: 예문이 많으면 번역이 예문의 이름·숫자에 끌려갑니다. TM 10개에서 오염(원문 밖 이름·숫자)은 거의 0이었고, 최대 20개(실제 평균 16개)에서도 번역 귀속 평가의 오염은 0이었습니다(2026-12-03~04, kwp·fmt).
- 알려진 한계(2026-12-04): 몫 자리가 6개를 다 쓰는 일이 드물어 문장당 평균 4자리가 빕니다. 일반 자리의 감쇠(0.5^고른 수) 때문에 목록마다 사실상 1~2위만 뽑혀, 공식 근거가 문장 목록 1~2위나 절 목록 2~5위에 있어도 빠집니다(번역 귀속 평가에서 DB 근거가 있는데 프롬프트에 없던 26지점 중 14지점). 남는 자리를 일반 자리가 채우면(전체 20) 골든셋 TM 지점이 156 → 166/185로 늘고 잃는 지점은 없습니다(선택만 다시 한 모의). 예문을 늘리면 오염되므로, 예문이 모자라 생긴 문제가 아니면 늘리지 않기로 했습니다(2026-12-05).

### 4.3 관련 규칙

- 규칙 설명 Dense(`glossary_desc`) 상위 3개 중 유사도 0.35 이상 + 사전에 걸린 게임 용어 중 규칙 문장이 있는 것, 합쳐 최대 6개(`rules_top`, `rules_min_sim`, `rules_max`).
- 문서는 "표제어: definition relevant_rule(앞 400자)"(영어)입니다. 규칙은 표제어보다 설명으로 찾습니다. 표제어로는 안 걸리는 Insane·Mental Trauma·Deckbuilding Requirements 같은 개념을 잡습니다.
- 원문에 글자 그대로 있는 더 긴 용어에 통째로 들어가는 짧은 후보는 뺍니다(`inside_literal_drop`: each investigator가 있으면 설명 검색으로 들어온 Investigator, mental trauma가 있으면 Trauma). 긴 쪽이 변형 표기로만 걸렸으면(evade로 걸린 Evade Action) 짧은 쪽을 남깁니다.
- 프롬프트에는 대상 언어 규칙서 문장(`relevant_rule_<lang>`) 앞 두 문장, 없으면 영어 정의를 넣습니다.
- 개수: 100문장 Sonnet 평가에서 6개와 3개가 같았습니다(공식대로/뜻은 맞음/틀림 379/92/9 대 378/94/8). 칸이 평균 531자(프롬프트의 약 6%)라 6개로 둡니다. 4~6번째는 주로 사전 적중 게임 용어이고 Perform·Move Action·Reveal 같은 필요한 개념이 섞여 있습니다.

### 4.4 운영

- **상시 서빙.** 질의 벡터는 `src/retrieval/serving.py`가 문장마다 두 서버(Vultron `/v1/queries`, Nemotron-Embed `/v2/embed`)를 불러 만듭니다. 주소는 `config/rag/default.yaml`의 `retrieval.late_interaction_url`, `retrieval.dense_url`입니다.
- 단독 측정(2026-11-30): Vultron 1문장 116ms(묶어 보내도 빨라지지 않음, 최대 초당 약 9문장), Dense 86ms. `tm_chunks.vector`의 IVF_HNSW_SQ 색인은 정확 검색 대비 상위 20 겹침 0.971에 130ms → 4ms. `retrieve()`는 인코딩 포함 중앙값 340ms입니다.
- 질의 벡터 공급자(`QueryVectorSource`)는 캐시와 서빙이 같은 모양이라, 실험은 미리 계산한 벡터를 넣어 같은 코드를 돌립니다.

## 5. 프롬프트 조립

`src/translation/prompt/`. 템플릿은 `markdown_and_prompt/`(Core 5종, 조각, 게임 프로필)입니다.

### 5.1 구조

- **Core**: 텍스트 종류별(`core_rules`, `core_flavor`, `core_story`, `core_name`, `core_generic`). 게임 프로필(`games/ahlcg/profile.json`)의 장르·문체를 넣습니다. 한국어 문체는 `register_by_lang.ko`: 규칙, 시나리오 지시, 서술·이야기 텍스트 모두 합니다체, 인용 대사·편지·인용구만 화자의 말투. 대사는 말하는 어미(-어요, -ㅂ니다, 반말)를 쓰고 메모체 '-음/-함'은 원문이 메모·기록일 때만 씁니다(캠페인 대사 '여전함·횡설수설함'이 2회 모두 합니다체로 바뀜).
- **Tier 1**(결정적, 조각 머리말의 `trigger`와 `priority`): 문맥 정보, 아이콘 자리표시, 보호 고유명사, 키워드 표지, 서식 미러링, 용어집(P1), 문형 틀, TM(P2), 제안 명사(P3), 관련 규칙, TM 태그 보호.
- **문형 틀**(`tier1_statement_patterns`): 원문에 걸린 규칙 문형(`games/ahlcg/data/statement_patterns.json`, 정규식)을 `- Pattern: 영어 구문 ⇒ 대상 구문; … | Note: …` 한 줄로 넣습니다(`RAGContext.patterns`, 형태별 짝은 `raw["patterns"]`). 사양은 2026-12-04 사람 검토로 확정했습니다(48 → 30개). 기준: 자연스럽게 옮겨도 공식 번역과 같은 문형(if, must, cannot, instead, unless 등)은 넣지 않고, 게임 용어·관례가 들어가 문형 정보 없이는 틀리기 쉬운 것(when … would, 치워 두었던, 쌍점 앞 비용, 난이도를 넘어선 차이, 강제·폭로·목표 표기 등)만 둡니다. 틀은 구문만 적고 구문 밖 나머지 문장 자리는 적지 않습니다. 정규식은 태그를 걷은 글자에 걸므로 `<b>Forced</b>`처럼 태그를 찾던 4개는 한 번도 걸리지 않았고(고침), 문장 첫머리 대문자를 놓치던 것도 고쳤습니다. 문형은 TM 몫 자리의 요소이기도 해서, 흔한 문형을 빼면 몫 자리가 정보 있는 예문에 돌아갑니다(문형이 걸린 TM 7,993 → 5,203행).
- **Tier 2**(상황): 대화 말투, 논리·수식어, 이야기 속 규칙체, 감각 표현, TM 부분 겹침 경계, 능력 테스트·혼돈 토큰(게임 조각). 5.3절의 방식으로 고릅니다.

### 5.2 용어집 칸 (P1)

- 용어집 항목은 한 줄 공통 형식입니다: `- 원문 = 번역 | Pattern: 영어 틀 ⇒ 대상 틀; … | Note: …`. `=`는 쓸 번역, `⇒`는 영어 구문의 대상 언어 꼴, `;`는 서로 다른 틀, `/`는 한 틀 안의 선택지(하나만 고름)입니다. 예전 형식("A → B — usage: C → D / E → F")은 `→`가 세 뜻, `/`가 두 뜻이라 downgrade → 약화가 Upgrade의 선택지처럼 읽혔습니다.
- DB에는 쓰임새 문자열(`usage_pattern`, `영어 → 대상 / 영어 → 대상 (메모)`)을 그대로 두고, 검색이 항목을 만들 때 틀과 메모로 나눕니다(`src/retrieval/usage.py`: 화살표 있는 조각마다 새 틀, 화살표 없는 조각은 앞 틀의 선택지, 끝에 띄어 쓴 대상 언어 괄호는 메모). TM 예문은 `[EN] … [KO] …` 블록 그대로입니다.
- 영어 예만 있던 쓰임새 43개는 공식 번역 근거로 대상 틀을 만들어 사람이 검수했습니다(29개 유지, 14개 비움: 전처리가 대치하는 능력 키워드, 번역과 같은 틀, 잘못 붙은 값). Upgrade(향상)와 Downgrade(약화), Play Area(플레이 영역), Replace(대체)는 게임 용어로 따로 둡니다.
- 지시: 용어집 값은 사전형이니 문장에 맞게 활용할 것, 원문이 그 메커니즘을 말할 때만 적용할 것, 빗금으로 적힌 조사 표기(을/를)는 하나만 고를 것. TM과 용어집이 다르면 용어집을 따릅니다.
- 키워드 칸은 셋으로 나눕니다(`features.split_keywords`). 표지 있는 특성은 전처리가 원문에 `[[번역]]`으로 넣었으므로 다시 보이지 않고, 확정 번역이 없어 영어로 남은 것만 "Keywords & Traits"에 둡니다. 표지 없는 특성은 "Unmarked Trait Words (conditional, not mandatory)"(카드 본문은 특성 지칭에 `[[ ]]`를 붙이니, 카드 종류 바로 앞처럼 특성을 가리킬 때만 쓰고 이름·직함·보통 낱말이면 무시), 대치되지 않은 능력 키워드는 "Unreplaced Keyword Names (conditional, not mandatory)"에 둡니다. P1 머리말은 조건부 칸을 강제 규칙의 예외로 적습니다. 근거: 표지 없는 키워드를 조건부로 바꾸자 388/86/6(이전 379/93/8). 문장 종류별 거르기·아이콘 제외 뒤 이 정리를 더한 번역은 407/53/20(직전 416/46/18, 늘어난 틀림은 정규식이 놓친 같은 뜻 표현), 조건부 칸 항목을 잘못 쓴 번역은 없었습니다.
- 고유명사 칸도 둘로 나눕니다. 원문에 대소문자까지 같은 꼴로 있는 이름(관사 The/A/An은 빼고, 복수·소유격 꼬리는 받음, `retrieve.name_in_case` → `raw["name_case"]`)만 "Proper Nouns"에, 소문자 보통 낱말에 걸렸거나 점수로만 걸린 후보는 "Possible Names (conditional, not mandatory)"에 둡니다(원문에 없는 지명·이름을 더하지 말라는 안내 포함). 계기: 소문자 'the locals'가 조우 세트 'The Locals = 인스머스 토박이'에 걸려 카드 10칸(Sonnet 2, Haiku 8)에 '인스머스'가 섞였습니다(2026-12-06). 바꾼 뒤 40문장 시험 Haiku high 87/10/1(이전 81/14/3), 10칸은 다시 번역해 '이곳 주민들', '마을 주민들' 등이 됐습니다.

### 5.2a 카드 문맥과 카드 이름 (2026-12-05)

- 카드 로더(`src/translation/loaders.py`)가 칸마다 카드 메타데이터(영어 이름·부제·종류·특성·시나리오, 같은 카드의 다른 칸 본문)를 붙이고, 카드마다 이름·부제·뒷면 이름 칸을 먼저 둔다. 문맥 칸(`tier1_context_info`)에 카드, 번역 중인 칸, 같은 카드의 다른 칸 본문(번역하지 않는 참고)이 들어간다. 레거시 `translation_service.generate_card_context`와 같은 방식이다.
- 이름 칸은 확정 고유명사와 글자가 같으면 그대로 쓰고, 아니면 카드 본문·플레이버를 문맥으로 번역한다. 한 문서(파일) 안은 순서대로 번역하므로(`BatchTranslator`), 먼저 번역된 이름이 같은 문서의 뒤 항목으로 넘어간다: 전처리 대치 사전에 더해지고, 용어집 고유명사 칸 앞쪽에 항상 들어간다(이 카드 이름이 맨 앞 'this card's own title', 다음은 원문에 나온 같은 문서의 카드 이름). 같은 원문의 검색 결과 항목은 빼서 이름 번역은 고유명사 칸 한 곳에만 보인다. 문맥 칸에는 영어 카드 정보만 둔다. 새 팩의 이름도 확정 이름과 똑같이 대치된다.
- 문서 안 TM(2026-12-05): 같은 문서에서 먼저 번역한 항목(이름·특성 칸 제외) 중 문장 종류가 같고 원문 어간 집합 Dice ≥ 0.5인 것을 최대 3개 TM 칸 맨 앞에 'Earlier translations in this document'로 넣는다(TM 전체 20 상한 안, 넘치면 일반 자리를 덜어낸다). 짝 카드(같은 문장에 이름만 다른 카드)가 같은 표현으로 옮겨진다. 결과 메타데이터에는 쓴 항목 id(`document_tm_used`)만 남긴다. 실행 사이에 저장해 다시 쓰지는 않는다(나쁜 번역을 골라낼 방법이 먼저 필요하다).
- 규칙문의 카드 이름은 후처리(`quote_card_names`)가 ‘ ’로 감싼다. 공식 카드 문장에서 원문의 카드 이름 89%(1,671/1,872)가 ‘ ’였고, 감싸지 않은 자리는 덱 구성 요구조건·시작 플레이 영역 목록, 결속(X) 괄호, 'X deck', 프로모 이름이었다(이 자리는 빼고, 대사인 이름은 “ ”). 원문 큰따옴표로 감싼 주요목적·주요사건 이름도 공식은 ‘ ’(26:3). 전처리가 이름을 `<<번역>>`으로 바꾸면 모델은 따옴표를 거의 붙이지 않았다(One Last Job 18/47 → 후처리 뒤 49/49). 플레이버·이야기 서술은 감싸지 않는다.

### 5.3 Tier 2 선택: Decision 2 질문과 코드 규칙 (2026-12-18)

- 조각 머리말의 `question`, `question_<id>`를 항목마다 요청 하나로 Gemini Decision 2(`gemini-decision-2`, Decisions API)에 묻습니다. 입력은 `{game, text_kind, source_text, translation_memory_examples}` JSON이고 원문은 대치 전 영어입니다. TM 예문은 앞 6개만 줍니다(실험 조건. 20개를 다 주면 TM 겹침 질문이 거의 늘 예).
- 질문 하나라도 0.3을 넘으면 켭니다(미결도 켬, 재현율 우선). 대사·능력 테스트 조각은 사실 하나씩 묻는 원자 질문(S3 문구), 나머지는 설명문을 그대로 묻는 조각 질문입니다. 판정 40건에서 조각마다 덜 놓친 쪽을 골랐습니다(규칙문 조각: 원자 질문 6/6 놓침, 조각 질문 1/6; 대사: 원자 0/3, 조각 3/3; TM 겹침: 조각 0/4).
- 코드 규칙(S3 사용자 판정): 논리 조각은 이야기 문장에서 끄고 규칙 문장에 `if`가 있으면 켭니다. TM 겹침 조각은 TM 예문과 단어 일치율이 0.10 미만이면 끕니다.
- 근거(`experiments/decision2_fragment_selection/`): 판정 40건에서 놓침/불필요 켬이 6/5, S3 당시 LLM 선택기(Qwen think)는 9/2. 조합을 같은 40건으로 골라 이 점수는 낙관적입니다. 실제 문서(dwl 473칸)에서 선택 비용 $1.68(Sonnet 5.5 low) → $0.039, 응답 중앙값 0.27초. 항목당 조각 1.61 → 1.89개: TM 겹침 280 → 445칸(실험에서도 88%가 켜짐), 대사 40 → 89, 감각 195 → 131, 논리 208 → 184.
- 예전 LLM 선택기의 즉석 메모는 짐작한 한국어 힌트가 섞여 용어 준수를 떨어뜨렸고(S3 0.835 → 0.897, 번역 귀속 평가), 이 선택기는 메모를 만들지 않습니다.

### 5.4 모델

- 기본 사전 설정은 `llm=anthropic`의 `claude-sonnet-5-5`입니다(2026-12-05 결정). 번역 effort는 `medium`입니다. 조각 선택은 번역 모델과 관계없이 Decision 2입니다(5.3절). 번역 귀속 평가에서 공식 형태가 검색 자료에 있으면 Sonnet은 틀림 0, Haiku 5.5는 94%가 공식대로였습니다.
- effort 약식 비교(40문장, `experiments/effort_cost/`)에서 Sonnet low·medium·high, Gemini 3.8 Flash low, Gemini 4 Hydrogen low가 모두 틀림 0, 공식대로 82~84/98이었습니다. Sonnet은 effort와 관계없이 문장당 약 $0.017(입력이 대부분), Gemini 3.8 Flash low는 $0.007이었습니다.
- 거절(안전 분류기, `ContentFilterError`) 때는 번역과 지침 선택 모두 `common.fallback_model`(기본 `gemini/gemini-4-hydrogen`, 번역 모델과 관계없이 하나)이 받습니다(pydantic-ai `FallbackModel`). 04317 역순 플레이버가 Sonnet에서 `bio`로 거절된 사례입니다.
- Claude 5 계열은 `temperature`를 거부하므로 보내지 않습니다(`null`). 구조화 출력은 pydantic-ai 기본(도구 출력)이고, 강제 `tool_choice`를 거부하는 Sonnet 5.5는 모델 프로필이 맞춥니다(`src/services/agent_factory.py`).
- 자체 vLLM의 Qwen(`llm=qwen_vllm`, 생각 끔 `qwen_vllm_nothink`)은 출력 상한 16384가 필요하고(생각 켬에서 500이면 답이 빈 적이 있음), 답 앞 빈 줄을 strip합니다.

## 6. 데이터

흐름과 관리 규칙은 `docs/DATA.md`에 있습니다. 설계상 중요한 점만 적습니다.

- **확정값만 쓴다.** 전처리 대치와 용어집은 사람이 확정한 번역(`__CURATED__` 또는 문자열)만 씁니다. 특성 `games/ahlcg/data/traits.json`, 능력 키워드 `games/ahlcg/data/ability_keywords.json`, 고유명사 `games/ahlcg/data/proper_nouns.json`, 게임 용어 `generated/game_terms` + `games/ahlcg/data/game_terms_overrides.json` + `games/ahlcg/data/game_terms_manual.json`.
- **고유명사 번역은 범위마다 다를 수 있다.** 공식 번역이 갈린 카드 이름은 같은 원문이 조우 세트·팩마다 다른 장소·카드를 가리키는 경우가 많습니다(한국어 41개 중 39개는 조우 세트나 팩 안에서는 하나: Security Office = 박물관 '경비실', Fortune and Folly '보안실'). 게임 프로필 `term_scope`가 어떤 용어 종류를 어떤 항목 메타데이터 키로 나눌지 정합니다(좁은 범위부터, 예 `{"proper_noun": ["encounter_code", "pack_code"]}`). 번역할 항목의 범위에서 쓰인 공식 번역의 다수결을 고르고, 그 범위에 쓰인 적이 없으면 게임 전체 다수결을 씁니다(`PreprocessConfig.for_scope`, 생성 파일의 `metadata.scoped`). 대치·이름 칸·용어집 고유명사 칸이 모두 같은 값을 봅니다. 특성·능력 키워드는 게임 공통 용어라 나누지 않습니다(프로필에 넣으면 멈춥니다). 큐레이션으로 표기를 덮은 이름(`metadata.override`)은 모든 범위에서 그 표기를 씁니다. 같은 범위 안에서도 갈린 이름(Casino Lounge)은 `curation_report.py`가 따로 보입니다.
- **공식 번역 짝은 로컬에서 만든다.** `games/ahlcg/data/official_tm/`(규칙 참조 안내서·규칙 보충 해설 짝, 정오표·FAQ 인용·허브 카드 목록의 공식 카드 문구)는 원본의 이용 조건 때문에 git에 넣지 않고 `build_rule_pairs.py`·`build_card_text_pairs.py`로 만듭니다(`docs/SOURCES.md`). 정오표의 개정 문구는 조우·시나리오 카드의 공식 번역을 볼 수 있는 유일한 공개 창구입니다.
- **FAQ 질의응답 전체는 TM에 넣지 않는다.** 옛 카드 이름·용어가 많기 때문입니다. FAQ 속 카드 문구 인용만 씁니다.
- **영어 규칙서는 최신 ArkhamDB**(`/rules`), 대상 언어는 한국어판 허브입니다(`games/ahlcg/scripts/build_rulebook.py`).
- **손으로 쓴 예문**(`games/ahlcg/data/translation_memory_manual.json`, 로컬 파일, git 제외)은 공식 표현(예: 정오표 01109의 Objective 문구)과 합니다체로 맞춥니다.

## 7. 평가와 근거

### 7.1 검색 평가 (3차, 2026-11)

- 쿼리 600개(dev 200, test 400), 독립 라벨. 설정은 dev에서 고르고 test는 보고만 했습니다. 라벨에 오류가 섞여 있어 전체 라벨과 엄격(strict) 라벨 두 판으로 냅니다.
- 주요 수치(test, 고유명사 Recall@10): E1 사전 0.838, E5 역방향 MaxSim 0.928, E1+E3+E5 0.963. 영어가 아닌 표기 벡터를 쓰던 버그를 고치고 z 보정을 더하자 풀 재현율이 더 올랐습니다(4.1절).
- TM 고유명사 커버리지@10(test): 가중합+BM25 0.924, 가중합+Dense 0.935, 가중합만 0.823.

### 7.2 번역 귀속 평가 (2026-12, `experiments/translation_attribution/`)

- 질문: 번역이 맞은 것이 검색 자료 덕인지 우연인지. 공식 번역이 있는 조우·시나리오·캠페인 문장 100개, 판단 지점 240개(공식 형태 정규식 + 뜻은 맞는 허용 표현). 같은 카드·같은 글자의 TM 행은 검색에서 빼서 정답이 예문으로 새지 않게 합니다.
- 맞음과 틀림을 함께 봅니다(공식대로/뜻은 맞음/틀림). 자료 없이 우연히 맞는 경우가 있어서, 지점마다 공식 형태가 프롬프트 자료에 있었는지(in_prompt)와 DB에 있는지(골든셋)를 같이 기록합니다.
- 골든셋: 지점마다 공식 형태를 담은 용어집·TM id 묶음(하나라도 있으면 충족). 검색 재현율은 이것으로 잽니다. 2026-12-02 기준 DB 근거의 73%(270/370)를 가져옵니다.
- 오염 지표: 원문 밖 이름·숫자, 규칙 설명 베끼기, 원문에 없는 규칙 용어(영어 표제어가 원문에 있으면 세지 않음).
- 결론: 공식 형태가 자료에 있으면 공식대로 옮기고(Haiku 94%, Sonnet 틀림 0), 같은 지점을 검색 없이 옮기면 21%만 공식대로입니다. 따라서 품질의 지렛대는 검색 재현율과 데이터입니다.
- 2026-12-04 상태(fmt, Sonnet 5.5): 회차당 공식대로 200~201/240, 틀림 0, 오염 0. 같은 설정을 반복해도 회차마다 6지점쯤 오르내려, 이 집합으로는 더 작은 개선을 구분하지 못합니다. 지점을 공식 근거 위치로 나누면 프롬프트에 있음 159(공식대로 94%), DB에 있으나 검색이 놓침 26(58%), DB에 없음 55(65%)입니다. 골든셋은 용어집 v60 기준으로 다시 계산했습니다(새 용어·쓰임새가 근거로 잡힌 14지점).

## 8. 기각하거나 보류한 것

| 항목 | 결론 | 근거 위치 |
|---|---|---|
| TypeSafe Jev로 Tier 2 조각·용어 판정 | 기각(조각 선택은 같은 틀로 Decision 2 채택, 5.3절) | `experiments/rejected/s3_jev_prompt_assembly/` |
| 용어 순위에 Dense(E4)·SPLADE·3-gram·EVIE | 쓰지 않음 | `experiments/retrieve_model_choice/` |
| 정방향 토큰 매칭, 역방향+정방향 RRF | 기각 | `experiments/term_token_level/` |
| 풀 안 모든 용어 기준 포함 관계 정리, 사전 적중을 품은 점수 채움 빼기 | 기각(규칙 개념 손실) | `experiments/term_token_level/subsume_variants.py` |
| 규칙 설명을 용어집 칸에 섞기(desc) | 기각, 대신 관련 규칙 칸 | `experiments/translation_attribution/` |

## 9. 참고

### 9.1 수동 선정 20문장 기준

- 사용자가 실제로 문제가 됐던 문장 20개를 고르고, 문장마다 꼭 들어가야 하는 항목(용어, 필요하면 TM)을 표시합니다. 형식은 jsonl(qid, text, text_type, required_ids, note)이고 위치는 `games/ahlcg/data/`로 정할 예정입니다.
- 합격 기준: 20문장 모두 필요한 항목이 최종 프롬프트에 빠짐없이 들어감(20/20). 빠지면 어느 지점에서 놓쳤는지(풀 밖, 문턱 아래 등)와 점수·순위를 적고 고칩니다. 특정 용어를 하드코딩하는 예외 규칙은 넣지 않습니다.

### 9.2 파일 구조

```
main.py                       Hydra 진입점
config/                       Hydra 설정(llm, rag, paths, cache, logging, cli)
src/cli/                      명령 구현
src/translation/              파이프라인, 전처리, 로더·리빌더, 결과 저장, 검증
src/translation/prompt/       PromptBuilder, Tier 1 판별, Tier 2 선택(Decision 2), 조각 로더
src/retrieval/                사전 매칭, 역방향 MaxSim, 후보 풀, TM 조회, 서빙 인코더
src/store/                    공용 DB 열기, 제품 용어집·TM 모으기
src/services/agent_factory.py pydantic-ai 에이전트와 모델 설정
src/data_generation/          기반 번역 자료 생성(번역 파이프라인과 별개)
scripts/                      게임 공통 데이터 생성·적재 진입점(벡터, 공용 DB)
games/<game>/                 게임 팩: profile.json, fragments/(게임 전용 지침), adapters/, scripts/(받기·짝·후보),
                              data/(사람이 정한 데이터, examples/ 형식 예시)
markdown_and_prompt/          Core·조각
tests/                        단위·통합 테스트
```

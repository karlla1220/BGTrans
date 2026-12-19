# 인코더 서버와 LLM 설정

BGTrans가 쓰는 외부 모델은 두 종류입니다.

| 종류 | 무엇에 쓰나 | 필요한 때 |
|---|---|---|
| 인코더 서버 2개(Dense, Late interaction) | 용어·TM·규칙 검색용 벡터 | DB를 만들 때와 번역할 때 모두 |
| LLM | 번역, 상황별 지침(Tier 2) 고르기, 번역 없는 용어 후보 만들기 | 번역할 때, 후보를 만들 때 |

설치와 데이터 구축 순서는 `docs/QUICKSTART.md`에 있습니다.

## 1. 인코더 서버

### 1.1 무엇을 띄우나

| 서버 | 모델(Hugging Face, 판) | 소프트웨어 | 포트·요청 | 환경 변수 |
|---|---|---|---|---|
| Dense | `nvidia/Nemotron-3.5-Embed-8B-BF16` @ `781e779e`(라이선스 OpenMDW-1.1) | vLLM 0.32.0 | `:8107`, `POST /v2/embed` | `BGTRANS_DENSE_URL` |
| Late interaction | `vultr/VultronRetrieverPrime-Qwen3.5-8B-v2` @ `0c37c703`(Apache-2.0) | sentence-transformers + FastAPI(`serving/late/server.py`) | `:8113`, `POST /v1/queries` | `BGTRANS_LATE_URL` |

- 둘 다 공개 모델이고 받을 때 로그인이 필요 없습니다.
- 출력은 둘 다 4096차원입니다. 검색 문턱값(`RetrieveSettings`, `docs/DESIGN.md` 4절)과 용어 점수 보정값은 이 두 모델로 맞췄습니다. 다른 모델을 쓰면 `src/retrieval/dense_encoder.py`·`late_encoder.py`의 `DIM`을 고치고, 벡터를 다시 만들고, 문턱값을 다시 맞춰야 합니다.
- 판(revision)을 고정합니다. Dense 모델의 판이 바뀌면 TM 청크 벡터가 달라지므로 `build_tm_dense.py`의 지난 출력을 지우고 다시 만듭니다.

대체 모델(GPU가 작을 때). 모델 카드에 같은 계열로 나온 것이고, 이 프로젝트에서 검색 품질을 재 보지는 않았습니다.

| 서버 | 모델 | 차원 | 라이선스 |
|---|---|---|---|
| Dense | `nvidia/Nemotron-3.5-Embed-8B-NVFP4`(8B 양자화) | 4096 | OpenMDW-1.1 |
| Dense | `nvidia/Nemotron-3.5-Embed-1B-BF16` | 2048 | OpenMDW-1.1 |
| Dense | `nvidia/Nemotron-3.5-Embed-1B-NVFP4`(1B 양자화) | 2048 | OpenMDW-1.1 |
| Late interaction | `vultr/VultronRetrieverCore-Qwen3.5-4.5B` | 토큰당 320 | Apache-2.0 |
| Late interaction | `vultr/VultronRetrieverFlash-Qwen3.5-0.8B`(bf16 약 1.6GB) | 토큰당 320 | Apache-2.0 |

- 어느 것으로 바꾸든 벡터를 모두 다시 만들고(`build_tm_dense.py`의 지난 출력을 지운 뒤 `build_term_tokens.py`, `build_term_desc_dense.py`, `build_tm_dense.py`, `build_lancedb.py`) 문턱값을 다시 맞춥니다. 차원이 다르면 `DIM`도 고칩니다.
- 문턱값: `uv run python scripts/calibrate_thresholds.py --lang ko`가 TM 원문 300문장에서 기본 인코더와 같은 비율의 후보가 문턱을 넘는 값(용어 풀 z 문턱, 관련 규칙 유사도 문턱)을 알려 줍니다. 기준 비율은 `src/retrieval/calibration_reference.json`에 있습니다. 나온 값을 `src/retrieval/retrieve.py`의 `RetrieveSettings`에 넣고, 몇 문서를 번역해 결과를 확인합니다.
- NVFP4판은 NVFP4를 지원하는 GPU(Blackwell 계열)에서 vLLM으로 띄웁니다.
- Late interaction 쪽은 양자화판이 없습니다.

### 1.2 하드웨어

- 개발에는 NVIDIA GB10(DGX Spark, 통합 메모리 121GiB) 한 대에 두 서버를 같이 띄웠습니다. 실제 사용량은 Dense 약 29GiB, Late interaction 약 33GiB입니다.
- 두 모델 모두 8B bf16이라 가중치만 약 16GiB씩입니다. 전용 GPU라면 서버마다 24GiB 이상이 안전합니다. GPU 하나에 같이 띄우면 Dense의 `GPU_MEM`(vLLM `--gpu-memory-utilization`)을 낮춰 Late interaction 몫을 남깁니다.
- Late interaction 서버는 요청을 하나씩 처리합니다(GPU 하나, 잠금). 한 요청에 최대 64문장입니다.

### 1.3 띄우기

Docker와 NVIDIA Container Toolkit이 있어야 합니다. 기본 이미지는 ARM(aarch64)용이라 x86_64 머신에서는 `VLLM_IMAGE=vllm/vllm-openai:v0.32.0`을 줍니다.

```bash
# Dense (:8107). 처음 띄울 때 모델을 받는다
serving/dense/run.sh
VLLM_IMAGE=vllm/vllm-openai:v0.32.0 GPU_MEM=0.85 serving/dense/run.sh   # x86_64, 전용 GPU 예시

# Late interaction (:8113). 컨테이너가 오프라인으로 돌므로 모델을 먼저 받는다
hf download vultr/VultronRetrieverPrime-Qwen3.5-8B-v2 --revision 0c37c703616237baf81c2f1e34ec183ace098d68
serving/late/run.sh
```

- 두 스크립트 모두 같은 이름의 컨테이너가 있으면 지우고 새로 띄웁니다. `--restart unless-stopped`라 머신을 다시 켜도 올라옵니다.
- 모델은 `~/.cache/huggingface`에 받아 두고 컨테이너에 연결합니다.
- 포트를 바꾸려면 `PORT=...`를 줍니다.

Late interaction 서버(`serving/late/server.py`)에서 알아 둘 점:
- Vultron 저장소의 채팅 틀은 질의가 아닌 입력을 모두 이미지 프롬프트로 바꿔 문서 텍스트를 버립니다. 서버가 시작할 때 틀을 고쳐 텍스트를 그대로 넘기고, 틀이 바뀌었으면 멈춥니다.
- 모델의 질의 틀이 끝에 `<|endoftext|>` 10개를 붙여서, 응답에는 토큰 수 + 10행이 옵니다. BGTrans가 그 10행을 잘라 냅니다(`late_encoder.QUERY_PAD`).

### 1.4 확인

```bash
# Dense
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8107/health          # 200
curl -s http://localhost:8107/v2/embed -H 'Content-Type: application/json' \
  -d '{"model":"nemotron-embed","input_type":"query","embedding_types":["float"],"inputs":[{"content":[{"type":"text","text":"Action: Test."}]}]}' \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["embeddings"]["float"][0]))'   # 4096

# Late interaction
curl -s http://localhost:8113/health       # {"ok":true}
curl -s http://localhost:8113/v1/queries -H 'Content-Type: application/json' \
  -d '{"texts":["Action: Test."],"encoding":"base64"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["shape"])'               # [14, 4096] (토큰 4 + 패딩 10)
```

### 1.5 BGTrans에 연결

```bash
export BGTRANS_DENSE_URL=http://<서버>:8107
export BGTRANS_LATE_URL=http://<서버>:8113
```

- 데이터 스크립트(`build_rule_pairs.py`, `build_card_text_pairs.py`, `build_term_tokens.py`, `build_term_desc_dense.py`, `build_tm_dense.py`)는 이 변수를 `--url`의 기본값으로 씁니다.
- 번역 실행은 `config/rag/default.yaml`의 `retrieval.*_url`이 같은 변수를 읽습니다. 한 번만 바꿀 때는 `retrieval.dense_url=...`처럼 Hydra 인자로 줍니다.
- 서버가 내려가 있으면 검색이 오류(`MissingQueryVectors`, 연결 오류)로 멈춥니다. 조용히 검색 없이 번역하지 않습니다.

### 1.6 API 형식

다른 서버 소프트웨어로 같은 모델을 띄우려면 이 형식만 맞추면 됩니다.

- Dense `POST /v2/embed`
  - 요청: `{"model": "nemotron-embed", "input_type": "query"|"document", "inputs": [{"content": [{"type": "text", "text": "..."}]}], "embedding_types": ["float"], "truncate": "END"}`
  - 응답: `{"embeddings": {"float": [[4096개], ...]}}`. BGTrans가 다시 정규화합니다.
  - TM 청크와 규칙 설명은 `document`, 번역할 문장은 `query`로 보냅니다.
- Late interaction `POST /v1/queries`
  - 요청: `{"texts": ["..."], "encoding": "base64"}`(최대 64개)
  - 응답: `{"data": [{"shape": [행 수, 4096], "dtype": "float16", "data": "<little-endian float16 base64>"}]}`
  - 용어 표기와 번역할 문장을 모두 질의 쪽으로 인코딩합니다. 모델 카드에 텍스트 입력은 질의 경로만 문서화돼 있기 때문입니다.

## 2. LLM

### 2.1 어디에 쓰나

| 쓰는 곳 | 설정 | 기본 모델 |
|---|---|---|
| 번역(`llm.translate`) | Hydra 사전 설정 `llm=<이름>` | `llm=anthropic`: `claude-sonnet-5-5`, effort medium |
| 상황별 지침 고르기(Tier 2 선택기) | `config/config.yaml`의 `selector`(`BGTRANS_SELECTOR_MODEL`, 키 `GEMINI_API_KEY`) | `gemini-decision-2`(번역 모델과 관계없음) |
| 거절 대체(안전 분류기가 거절할 때만) | `BGTRANS_FALLBACK_MODEL` | `gemini/gemini-4-hydrogen` |
| 번역 없는 용어 후보 만들기(`propose_*_translations.py`) | 스크립트 `--model`, `--key-file` | `claude-opus-5-5`(Anthropic API 직접) |

번역 파이프라인과 후보 생성은 별개입니다. 후보 생성은 Hydra 설정을 읽지 않고 Anthropic API를 바로 부릅니다.

### 2.2 사전 설정

키는 환경 변수로만 줍니다. 저장소나 `$BGTRANS_DATA_DIR`에 두지 않습니다(BGTrans는 `.env`를 직접 읽지 않으니 `set -a; source .env; set +a`로 불러옵니다).

| 사전 설정 | 키 | 모델 변수(기본값) | 메모 |
|---|---|---|---|
| `llm=anthropic`(기본) | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL`(`anthropic/claude-sonnet-5-5`) | Claude 5는 `temperature`를 거부하므로 `null` |
| `llm=gemini` | `GEMINI_API_KEY` | `GEMINI_MODEL`(`gemini/gemini-3.8-flash`) | thinking은 `reasoning_effort` |
| `llm=openrouter` | `OPENROUTER_API_KEY` | 설정 파일(`openrouter/google/gemma-4-31b-it`) | 제공자를 bf16 하나(`open-inference/bf16`)로 고정하고 대체하지 않습니다. 그 제공자가 내려가면 오류로 멈춥니다 |
| `llm=qwen_vllm`, `qwen_vllm_nothink` | `VLLM_API_KEY`(기본 `EMPTY`) | `VLLM_MODEL`(`openai/qwen3.8-flash-next`), `VLLM_BASE_URL`(`http://localhost:8000/v1`) | 직접 띄운 vLLM. `nothink`는 Qwen thinking을 끕니다 |
| `llm=lm_studio` | `LM_STUDIO_API_KEY` | `LM_STUDIO_MODEL`, `LM_STUDIO_BASE_URL`(`http://127.0.0.1:1234/v1`) | 로컬 LM Studio |

- 거절 대체 모델은 Gemini API로 부릅니다. 이 모델을 쓸 수 없으면 `BGTRANS_FALLBACK_MODEL=gemini/gemini-3.8-flash`처럼 바꿉니다.
- `GEMINI_API_KEY`는 어느 사전 설정이든 필요합니다(지침 선택기와 거절 대체).
- 키가 비면 기본값 `test-api-key`가 들어가 `invalid x-api-key` 같은 오류가 납니다.

### 2.3 쓰기

```bash
export ANTHROPIC_API_KEY=... GEMINI_API_KEY=...

# 한 문장
uv run bgtrans llm=anthropic cli=quick 'cli.input="[action] Investigate."' cli.reference=rules

# 다른 모델·effort로 한 번만
ANTHROPIC_MODEL=anthropic/claude-haiku-5-5 uv run bgtrans llm=anthropic cli=quick 'cli.input="..."'
uv run bgtrans llm=anthropic llm.translate.reasoning_effort=high cli=quick 'cli.input="..."'

# 직접 띄운 vLLM
VLLM_BASE_URL=http://<서버>:8000/v1 VLLM_MODEL=openai/<모델> uv run bgtrans llm=qwen_vllm cli=full cli.input=test_source/test_card.json

# 용어 후보(비용 큼: 묶음마다 Opus를 부른다). --dry-run이면 모델을 부르지 않고 프롬프트만 쓴다
uv run python games/ahlcg/scripts/propose_proper_noun_translations.py --lang ko --dry-run
uv run python games/ahlcg/scripts/propose_proper_noun_translations.py --lang ko --model claude-sonnet-5-5
```

### 2.4 모델 연결 규칙과 새 사전 설정

`src/services/agent_factory.py`가 모델 이름과 `base_url`로 연결 방식을 정합니다.

1. `base_url`이 있으면 OpenAI 호환 연결입니다(`openrouter/`·`openai/` 접두어는 뗍니다).
2. `anthropic/`·`claude-`로 시작하면 Anthropic입니다.
3. `gemini/`·`gemini-`로 시작하면 Gemini입니다.
4. 나머지는 OpenAI입니다.

새 사전 설정은 `config/llm/`의 파일을 본떠 `# @package _global_` 아래에 `llm.prompt`, `llm.translate`를 둡니다. 칸은 `model_id`, `api_key`, `base_url`, `temperature`, `max_tokens`, `reasoning_effort`, 그리고 필요하면 `fallback_model_id`, `fallback_api_key`, `extra_body`입니다. 키와 주소는 `config/config.yaml`의 `common.*`처럼 환경 변수에서 읽게 합니다.

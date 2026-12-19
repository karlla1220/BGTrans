# Term Curation Guide

> 특성·능력 키워드·고유명사의 번역을 만들고 사람이 확정하는 방법

## Overview

번역 모델은 키워드와 이름의 번역을 정하지 않는다. 전처리가 확정된 번역으로 먼저 대치한다(특성 `[[번역]]`, 능력 키워드·고유명사 `<<번역>>`).
확정값은 저장소 `games/ahlcg/data/`의 큐레이션 파일에 있다.

| 파일 | 내용 | 후보를 만드는 곳 |
|---|---|---|
| `games/ahlcg/data/traits.json` | 카드 특성 | `games/ahlcg/scripts/build_card_pairs.py --update-curation`(공식 번역), `games/ahlcg/scripts/propose_term_translations.py --kind trait` |
| `games/ahlcg/data/ability_keywords.json` | 능력 키워드(`metadata.form`: plain, number, paren, uses) | `games/ahlcg/scripts/propose_term_translations.py --kind keyword` |
| `games/ahlcg/data/proper_nouns.json` | 공식 번역이 없는 고유명사(카드·조우 세트·시나리오·팩 이름) | `games/ahlcg/scripts/propose_proper_noun_translations.py` |

공식 번역이 있는 고유명사는 생성 파일 `$DATA/generated/card_pairs/proper_nouns_final.json`에 있다. `games/ahlcg/data/proper_nouns.json`의 확정값은 그 위에 덧씌운다.

## 값의 형식

```json
{"translations": {"ko": "조사"}}                                  // 문자열: 확정(공식 번역)
{"translations": {"ko": ["조사", "수색", "탐색"]}}                  // 확정 전 후보 목록
{"translations": {"ko": ["조사", "수색", "탐색", "__CURATED__"]}}   // 확정: 첫 값을 쓴다
```

- 전처리는 문자열과 `__CURATED__` 리스트의 첫 값만 쓴다. 확정 전 후보는 쓰지 않는다.
- 도구는 확정값을 지우거나 바꾸지 않는다. 카드 데이터를 다시 만들어도 확정값은 남는다.
- 생성 결과는 `metadata.generated[lang]`(1순위, 후보별 근거, 고유명사는 확신 `certain`/`ambiguous`)에, 공식 번역별 카드 수는 `metadata.votes[lang]`에 있다.

## 흐름

```bash
# 1. 카드 데이터와 특성 목록을 다시 만든다(새 특성·공식 후보를 games/ahlcg/data/traits.json에 병합)
uv run python games/ahlcg/scripts/build_card_pairs.py --update-curation

# 2. 번역이 없거나 공식 번역이 갈린 항목의 후보를 만든다(claude-opus-5-5, --key-file 또는 ANTHROPIC_API_KEY)
uv run python games/ahlcg/scripts/propose_term_translations.py --file games/ahlcg/data/traits.json --kind trait --lang ko
uv run python games/ahlcg/scripts/propose_term_translations.py --file games/ahlcg/data/ability_keywords.json --kind keyword --lang ko
uv run python games/ahlcg/scripts/propose_proper_noun_translations.py --lang ko      # 팩 단위로 묶어 보낸다

# 3. 사람이 확정한다(기본 파일 games/ahlcg/data/traits.json)
uv run python -m src.data_generation.keywords curate --lang ko [--file FILE] [--dry-run]
uv run python -m src.data_generation.keywords curate --lang ko --file games/ahlcg/data/proper_nouns.json --approve-certain

# 진행 상황
uv run python -m src.data_generation.keywords stats --lang ko [--file FILE]
```

변경은 `git diff`로 검토하고 커밋한다. 생성 스크립트는 `--dry-run`으로 프롬프트만 볼 수 있다.

## 큐레이션 화면

후보마다 공식 카드 수, 추천(★)과 근거가 나온다. 엔터는 추천 후보를 고른다.

```
[1/14] EN: Hardship
  1. 곤경  (공식 2장, ★추천)
       …
  2. 결함  (공식 1장)
  e. (직접 입력)
  0. (비워두기)
  s. (영문 그대로)
```

- `1..N`, `e`: 확정(`__CURATED__`를 붙인다)
- `0`, `s`: 임시. 다음 큐레이션에 다시 나온다
- `--approve-certain`: 생성 결과가 확신(`certain`)인 항목을 1순위로 한꺼번에 확정하고, 나머지만 묻는다

## 공식 표기를 덮기와 범위

- 공식 번역이 있는 이름은 큐레이션이 덮지 않습니다(공식이 나중에 생기면 큐레이션은 물러납니다). 공식 표기를 일부러 바꾸려면 `metadata.override.<언어>`에 이유를 적습니다(`{"official": "<공식 표기>", "why": "..."}`). 이렇게 정한 표기는 모든 범위에서 씁니다.
- 공식 번역이 조우 세트·팩마다 다른 고유명사는 게임 프로필 `term_scope`(`games/<game>/profile.json`)로 범위별 번역을 씁니다(`docs/DESIGN.md`). 같은 범위 안에서도 갈린 이름만 위의 덮기로 하나를 고릅니다.
- `games/ahlcg/scripts/curation_report.py --lang <언어>`가 확정 안 된 용어와 같은 범위 안에서 갈린 이름을 보여 줍니다(`bootstrap.sh` 마지막 단계).

## 헬퍼

```python
from src.data_generation import CURATED_FLAG, _is_curated, _get_keyword_value
```

## 관련 파일

- `src/data_generation/keywords.py`: `curate`, `stats`, `approve_certain`
- `games/ahlcg/adapters/card_pairs.py`: 카드 짝, 특성 목록, 큐레이션 병합(`merge_trait_curation`)
- `games/ahlcg/adapters/term_proposals.py`, `games/ahlcg/adapters/proper_noun_proposals.py`: 후보 생성 자료와 프롬프트
- `src/translation/preprocess.py`: 확정값으로 대치(`replace_ability_keywords`, `tag_proper_nouns`, `replace_keywords`, `translate_traits_line`)

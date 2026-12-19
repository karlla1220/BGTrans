# 원본 자료와 이용 조건

BGTrans 저장소에는 공식 번역 본문을 넣지 않습니다. 아래 원본을 각자 받아(`games/ahlcg/scripts/fetch_sources.py`) 로컬에서 만듭니다. 공식 번역이 없는 언어의 비공식 번역은 BGTrans가 취합한 결과를 저장소에 둡니다(아래 "저장소에 있는 것"). 받은 자료의 이용 조건은 각 원본을 따릅니다. 이 저장소의 Apache-2.0 라이선스는 코드와 저장소에 있는 파일에만 적용됩니다.

## Arkham Horror: The Card Game (`games/ahlcg`)

| 원본 | 받는 곳 | 쓰는 곳 | 메모 |
|---|---|---|---|
| ArkhamDB 카드 데이터 | https://github.com/Kamalisk/arkhamdb-json-data | 카드 짝·TM·고유명사·특성(`build_card_pairs.py`), 카드 문구 짝 | 영어 원문과 커뮤니티가 모은 각 언어 공식 카드 번역 |
| ArkhamCards 데이터 | https://github.com/zzorba/arkham-cards-data | 캠페인 가이드·시나리오 문장 짝(`.po`), 용어 후보의 문맥 | |
| ArkhamDB 규칙·FAQ | https://arkhamdb.com/rules, https://arkhamdb.com/faqs | 영어 규칙서, 규칙·FAQ 짝 | 페이지를 받아 둔다(`arkhamdb-web/`). 요청 사이에 쉰다(`--faq-delay`) |
| 한국어판 자료 허브 | https://github.com/arkhamfiles/arkhamfiles.github.io | 한국어 규칙 참조 안내서, 규칙 보충 해설, FAQ, 정오표 | 개인·비상업 이용만 허용. 받은 자료를 다시 배포하지 않는다 |
| 일본어 팬 번역(BGG kotsume) | BoardGameGeek 파일 페이지(로그인 필요) | 일본어 카드 칸 덧씌움, 일본어 규칙서 | 비공식 번역. 취합 결과를 저장소에 둔다(`games/ahlcg/data/overlays/README.md`) |

게임 이름, 카드 본문, 규칙서와 그 공식 번역의 권리는 Fantasy Flight Games와 각 지역 출판사에 있습니다. BGTrans는 이들과 관계가 없습니다.

## 저장소에 있는 것

- 큐레이션 결정(공식 번역이 없는 용어에 대해 후보 생성과 사람 검토로 정한 값): 고유명사 `proper_nouns.json`(공식 번역은 들어 있지 않다), 특성 `traits_curated.json`(확정값만. 공식 번역은 빌드할 때 카드 데이터에서 다시 채운다, `export_public_curation.py`).
- 비공식 번역 취합: 일본어 팬 번역을 ArkhamDB 카드 칸에 이은 `overlays/ja_fan_pdf.jsonl`, 팬 번역 규칙 참조서에서 옮긴 `rulebooks/Rule_Reference_ja.md`. 번역 저작자는 원 번역자입니다.
- 사람이 정한 결정: 수동 용어집, 능력 키워드, 키워드 형태(`keyword_forms.json`), 규칙 문형 사양(`statement_patterns.json`), 손으로 쓴 예문, 게임 프로필과 프롬프트(`markdown_and_prompt/`, `games/ahlcg/fragments/`).
- 게임 용어 보강 기반 `game_terms_base.json`: 용어마다 정의·분류·관련 규칙 요약(영어). 예문과 대상 언어 규칙 문장은 빌드할 때 다시 붙인다.
- 형식 예시 `games/ahlcg/data/examples/`: 규칙 짝, 카드 문구 짝, 특성·고유명사 큐레이션 항목 몇 개. 로컬에서 만든 파일이 이 모양인지 볼 때 씁니다. 규칙 짝·카드 문구 짝 예시의 `ko` 칸은 공식 번역이 아니라 이 도구의 번역 결과입니다(카드 문구와 손 예문 `translation_memory_manual.sample.json`은 공식 한국어 본문이 없는 The Path to Carcosa 'Curtain Call'의 주요목적·주요사건 카드).

## 추천 참고 자료

번역 품질을 높일 때 먼저 볼 자료입니다.

- **공식 규칙 참조 안내서**(대상 언어판): 게임 용어와 문형의 기준. 허브의 `raw/rule_reference.html`.
- **정오표·FAQ**: 조우·시나리오 카드의 공식 번역은 여기 인용된 문구가 거의 유일한 공개 창구입니다.
- **ArkhamDB 카드 번역**: 플레이어 카드 공식 번역. 특성·키워드·고유명사의 기준.
- **ArkhamCards 캠페인 번역**: 캠페인 가이드 문체와 고유명사.
- 프롬프트의 구조와 각 조각의 쓰임은 `markdown_and_prompt/README.md`, 설계 근거는 `docs/DESIGN.md`.

# 비공식 번역 덧씌움

공식 번역이 없는 언어의 커뮤니티 번역을 ArkhamDB 카드 칸에 붙인 결과입니다. `build_card_pairs.py`가 이 폴더의 `*.jsonl`을 늘 읽고, 공식 번역이 없는 칸만 채웁니다(공식 번역이 있으면 그것이 이깁니다). 채운 칸의 출처는 `metadata.translation_source`에 남고, 그 뒤 TM·고유명사·특성으로 이어집니다.

레코드: `{key, field, lang, text, source, face, pdf_side, partial?}`. `key`는 ArkhamDB 카드 코드, `field`는 칸(name, subname, text, flavor, traits, back_*). `partial`은 본문 일부 줄만 이은 칸입니다.

## `ja_fan_pdf.jsonl` (일본어)

- 번역: BoardGameGeek 사용자 kotsume의 *Arkham Horror: The Card Game* 일본어 팬 번역 카드 PDF 32개(코어 세트와 확장별 `*_Cards_J_*.pdf`). 비공식 번역이며 번역 저작자는 kotsume입니다.
- 취합: BGTrans가 PDF의 카드 면을 ArkhamDB 카드(`arkhamdb-json-data` c32fd70)에 잇고, 본문 문단을 영어 줄에 뜻 유사도로 붙였습니다(`games/ahlcg/scripts/build_ja_fan_pdf.py`, 2026-12-18). PDF 자체 오류 42곳을 고치고 영어와 내용이 맞지 않는 레코드 188개를 뺐습니다(`../ja_fan_fixes.json`). 레코드 6,916개.
- PDF가 있으면 같은 스크립트로 다시 만들 수 있습니다: `build_ja_fan_pdf.py --src <PDF 폴더> --out <폴더>` 뒤 출력의 `overlay.jsonl`을 여기에 둡니다.

`../rulebooks/Rule_Reference_ja.md`는 같은 번역자의 규칙 참조서 팬 번역(2016-10-11판)에서 용어집 항목을 옮긴 것입니다(`build_rulebook_ja_fan.py`). 일본어 게임 용어를 만들 때 대상 언어 규칙서로 씁니다.

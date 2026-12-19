---
name: tier1_protected_proper_nouns
tier: 1
trigger: has_protected_nouns
priority: 25
description: Rules for handling pre-translated <<...>> proper noun and ability keyword markers
---
### Pre-Translated Proper Nouns and Keywords (`<<...>>`)
- Text inside double angle brackets (`<<...>>`) has already been replaced with its canonical {{lang_tgt_name}} proper noun or ability keyword (e.g. a keyword line such as `<<X>>. <<Y>>.`).
- **Keep the Inner Text Unchanged**: Do NOT alter or re-translate the text inside `<<...>>`.
- **Strip the Angle Brackets in Output**: Remove the surrounding `<<` and `>>` markers (and never convert them into `《...》`) in your final translation, attaching natural {{lang_tgt_name}} grammatical particles directly to the noun.

---
name: tier1_rag_p1_glossary
tier: 1
trigger: has_rag_p1
priority: 40
description: Priority 1 Mandatory Glossary, Keywords, and Proper Nouns
---
### Priority 1 — Mandatory Terminology (Strict Compliance)
Whenever any of the following source terms, keywords, or proper nouns appear in the source text, you **MUST** use the exact {{lang_tgt_name}} translation listed below.
Each entry: `Source = translation | Pattern: English construction ⇒ {{lang_tgt_name}} form; … | Note: …`.
- `=` gives the translation to use. It is a dictionary form: conjugate it to fit the sentence.
- `Pattern` lists constructions. When the source uses one, follow its {{lang_tgt_name}} form. `;` separates different constructions; `/` inside one construction lists alternatives (pick the one that fits, never output both).
- `Note` explains when or how a pattern applies. It is guidance, not text to translate.
- Apply an entry only where the source actually expresses that mechanic. Sections labelled *conditional, not mandatory* are the exception: follow the condition stated in that section.
{{rag_p1_block}}

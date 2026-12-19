---
name: tier1_keyword_markers
tier: 1
trigger: has_keyword_markers
priority: 30
description: Rules for preserving [[...]] and _*...*_ trait/keyword markers
---
### Trait & Keyword Markers (`[[...]]`, `_*...*_`)
- Preserve the exact delimiter syntax (`[[...]]` or `_*...*_`) and total marker count from the source text.
- If the text inside `[[...]]` or `_*...*_` is already in {{lang_tgt_name}}, keep it verbatim inside its markers.
- If the text inside `[[...]]` or `_*...*_` is still in {{lang_src_name}}, translate it using the **Priority 1 Mandatory Reference** (if listed) while keeping the `[[...]]` or `_*...*_` delimiters intact.

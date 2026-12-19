# Fragment Authoring Guide

Each `.md` file in `fragments/` (or `games/<game_id>/fragments/`) starts with YAML-like frontmatter delimited by `---`:

```markdown
---
name: tier2_example_fragment
tier: 2
eligible_types: [rules, story]
requires_rag: [tm]
priority: 120
description: Concise condition for when this fragment applies (documentation).
question: Is this true: the source text ...?
---
### Section Title
- Concrete, non-redundant localization rule for {{lang_tgt_name}}.
```

## Frontmatter Fields
- `name`: Unique identifier for the fragment. Game-specific fragments in `games/<game_id>/fragments/` with the same `name` override global fragments.
- `tier`: `1` (deterministic rule trigger) or `2` (chosen by Decision 2 questions).
- `trigger` (Tier 1 only): Boolean attribute name on `SourceFeatures` (e.g., `has_icon_placeholders`, `has_protected_nouns`, `has_keyword_markers`, `has_html_tags`, `has_context_info`, `has_rag_p1`, `has_rag_p2_tm`, `has_rag_p3_nouns`).
- `eligible_types` (Tier 2): List of normalized `text_type` values (`rules`, `flavor`, `story`, `name`, `keywords`, `other`).
- `requires_rag` (Tier 2, optional): RAG categories that must be non-empty for this fragment to be offered (`p1`, `tm`, `nouns`).
- `priority`: Ascending integer sort order in the final system prompt.
- `description`: When the fragment applies, for people reading the file.
- `question`, `question_<id>` (Tier 2, required): yes/no questions sent to Gemini Decision 2 with the item as JSON (`game`, `text_kind`, `source_text`, and `translation_memory_examples` when TM exists); refer to the text as `` `source_text` ``. The fragment turns on if any answer is above 0.3. Question wording was measured in `experiments/decision2_fragment_selection/`; rerun it before changing a question.

---
name: tier1_icon_placeholders
tier: 1
trigger: has_icon_placeholders
priority: 20
description: Rules for preserving [ICON_N] placeholders
---
### Icon Placeholders (`[ICON_N]`)
- The source text contains pre-substituted icon tokens: {{detected_icon_placeholders}}.
- **Preserve Every Token Verbatim**: Output each `[ICON_N]` (or `<ICON_N>`) token with the exact same index and count. Never translate, renumber, split, or delete an icon placeholder.
- **Grammatical Integration**: Treat each `[ICON_N]` token as a noun or symbol in {{lang_tgt_name}} and attach appropriate {{lang_tgt_name}} particles/postpositions naturally after the closing bracket.

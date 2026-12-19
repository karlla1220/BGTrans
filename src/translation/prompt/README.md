# `src/translation/prompt/`

2-Tier prompt assembly engine for BGTrans:

- `features.py`: 0ms regex/metadata inspection (`detect_source_features`) for `[ICON_N]`, `<<...>>`, `[[...]]`, `_*...*_`, inline HTML tags, card metadata, and RAG P1/P2/P3 presence.
- `fragments.py`: Frontmatter parser, `GameProfile` loader, and `FragmentRegistry` supporting global (`markdown_and_prompt/fragments/`) and per-game (`markdown_and_prompt/games/<game_id>/fragments/`) overrides.
- `selector.py`: `PromptSelector` asks Gemini Decision 2 (`DecisionClient`) the fragments' `question` keys, applies code rules, and returns `FragmentSelection`; fast-path bypass for `name` and short `keywords`.
- `builder.py`: `PromptBuilder` combining Core + Tier 1 + Tier 2 into `PromptComponents`.

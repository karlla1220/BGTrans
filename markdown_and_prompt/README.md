# 2-Tier Modular Prompt System (`markdown_and_prompt/`)

BGTrans uses a **game-agnostic 2-Tier Prompt Assembly** architecture designed for `pydantic-ai`:

```
markdown_and_prompt/
├── core/                         # Always-on minimal Core prompts by text_type
│   ├── core_rules.md             # rules, keywords
│   ├── core_flavor.md            # flavor
│   ├── core_story.md             # story
│   ├── core_name.md              # name
│   └── core_generic.md           # fallback / other
├── fragments/                    # Reusable game-agnostic prompt fragments
│   ├── tier1_*.md                # Tier 1: Deterministic rule-triggered fragments
│   └── tier2_*.md                # Tier 2: situational fragments chosen by Decision 2 questions
└── games/                        # Game-specific profiles & fragment overrides
    └── ahlcg/
        ├── profile.json          # {{game_name}}, {{genre_tone}}, {{default_register}}
        └── fragments/
            └── tier2_*.md        # Game-specific Tier 2 fragments
```

## How Prompt Assembly Works

1. **Core Template (`core/*.md`)**:
   - Chosen deterministically from normalized `text_type` (`rules`/`keywords` → `core_rules.md`, `flavor` → `core_flavor.md`, `story` → `core_story.md`, `name` → `core_name.md`, `other` → `core_generic.md`).
   - Parameterized via `{{lang_src}}`, `{{lang_src_name}}`, `{{lang_tgt}}`, `{{lang_tgt_name}}`, `{{game_name}}`, `{{genre_tone}}`, and `{{default_register}}`.
2. **Tier 1 Deterministic Fragments (`fragments/tier1_*.md`)**:
   - Activated in 0ms by `detect_source_features()` in `src/translation/prompt/features.py` only when the corresponding structural feature or RAG category is actually present in the input item.
3. **Tier 2 Situational Fragments (`fragments/tier2_*.md` + `games/<game>/fragments/tier2_*.md`)**:
   - Filtered by `eligible_types` and `requires_rag`, then `PromptSelector` asks Gemini Decision 2 each candidate's `question` keys (one request per item, English source) and turns a fragment on when any answer is above 0.3; code rules adjust the logic and TM-guard fragments. Fast-path items (`name`, short `keywords`) skip it.

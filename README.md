# BGTrans

LLM translation for board game text, grounded in official translations through retrieval. Game-specific data, scripts and prompt rules live in a game pack under `games/<game>/`; the included pack covers *Arkham Horror: The Card Game* content (player and encounter cards, campaign guides, app locale files). Current targets are Korean (official translations) and Japanese (fan translation); the code takes the target language as a parameter.

## How it works

1. **Preprocess.** Icons become placeholders. Ability keywords, proper nouns and `[[traits]]` are replaced by their confirmed translations from curated data.
2. **Retrieve.** For each sentence, a shared local LanceDB supplies:
   - glossary entries (dictionary match plus late-interaction scoring);
   - translation-memory examples from three channels (shared terms, BM25, dense);
   - related rules from the Korean rulebook.
3. **Prompt.** A 2-Tier builder assembles the prompt. Tier 1 is deterministic: glossary, TM, related rules and markup rules. Tier 2 holds situational fragments, picked by asking Gemini Decision 2 the yes/no questions in each fragment plus a few code rules.
4. **Translate.** A pydantic-ai agent translates. Validators check icons, markers and tags and ask for a retry on failure.
5. **Write back.** Results go to JSONL, which can be resumed, and are then applied to the source files.

The repository ships no official translation text. You fetch the public sources (ArkhamDB, ArkhamCards, the Korean community hub) and build the official translation pairs and the shared DB locally; see [docs/SOURCES.md](docs/SOURCES.md). Curation decisions for terms with no official translation (proper nouns, traits) and an aggregated unofficial Japanese fan translation (`games/ahlcg/data/overlays/`) are included. Small format samples are in `games/ahlcg/data/examples/`; their Korean text is this tool's own output, not the official translation. Translations produced with the tool are not published here.

## Quick start

```bash
uv sync
export BGTRANS_DENSE_URL=http://...  BGTRANS_LATE_URL=http://...   # encoder servers, see docs/SETUP.md
games/ahlcg/scripts/bootstrap.sh    # fetch sources → build pairs, glossary, vectors → shared DB
export GEMINI_API_KEY=...           # always needed (Gemini Decision 2 picks prompt rules); a free AI Studio key works
uv run bgtrans llm=gemini cli=quick 'cli.input="[action] Investigate."' cli.reference=rules
uv run bgtrans llm=gemini cli=full cli.input=test_source/test_card.json
# other translators: llm=anthropic (ANTHROPIC_API_KEY), llm=openrouter, local vLLM / LM Studio (docs/QUICKSTART.md)
```

Building the DB and translating both need the two encoder servers. With a free Gemini API key ([AI Studio](https://aistudio.google.com/api-keys), no billing) every Gemini model the tool uses is on the free tier; free-tier prompts are used by Google to improve its products, and limits are per project (docs/QUICKSTART.md). Terms with no official translation are proposed by an LLM and confirmed by a person (curation); see [docs/DATA.md](docs/DATA.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | Setup, data build order, CLI, configuration, troubleshooting |
| [docs/SETUP.md](docs/SETUP.md) | Encoder servers (models, hardware, `serving/` scripts, health checks, API) and LLM presets |
| [docs/DESIGN.md](docs/DESIGN.md) | Pipeline, retrieval and prompt design, DB tables, evaluation evidence |
| [docs/JSONL_WORKFLOW.md](docs/JSONL_WORKFLOW.md) | Translate → JSONL → apply |
| [docs/CURATION.md](docs/CURATION.md) | Curating trait, keyword and proper-noun translations |
| [docs/DATA.md](docs/DATA.md) | Where data lives, build steps, curation format, rules for scripts |
| [docs/SOURCES.md](docs/SOURCES.md) | External sources, their terms of use, recommended references |

## Stack

Python 3.12 · uv · Hydra · pydantic-ai (Anthropic, Gemini, OpenAI-compatible endpoints) · LanceDB · Vultron (late interaction) and Nemotron-Embed (dense) encoder servers · Snowball stemming.

## License and data

Code is licensed under [Apache-2.0](LICENSE). The license covers the code and the files in this repository only; data you fetch keeps its source's terms (docs/SOURCES.md). Game names, card text and rulebooks belong to Fantasy Flight Games and their regional publishers; this project is not affiliated with them. The Korean community hub material is for personal, non-commercial use only, so do not redistribute what you build from it.

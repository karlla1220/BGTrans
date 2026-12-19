# JSONL-based Translation Workflow

## Overview

New translation architecture separating concerns:

```
Source File → Loader → Items → Pipeline → JSONL Results → Rebuilder → Output File
```

### Key Components

1. **Loaders** (`src/translation/loaders.py`)
   - Extract `TranslationItem` from files
   - Attach metadata for reconstruction
   - Support: cards, story, locale

2. **Pipeline** (`src/translation/pipeline.py`)
   - Single item processing: `translate_item(item) -> TranslationResult`
   - Stages: Preprocess → Retrieve (LanceDB) → Tier 1/Tier 2 prompt → Translate (pydantic-ai) → Postprocess (`docs/DESIGN.md`)
   - No file I/O, no batching

3. **ResultStore** (`src/translation/result_store.py`)
   - Append-only JSONL storage
   - Each result includes full context for reconstruction
   - Crash recovery: resume from last written line

4. **BatchTranslator** (`src/translation/batch.py`)
   - Iterate items → pipeline → JSONL
   - Progress tracking via tqdm
   - No checkpoints (JSONL is the checkpoint)

5. **Rebuilders** (`src/translation/rebuilders.py`)
   - Read JSONL → Apply to source files
   - **Directly replace original fields** (not `_ko` suffix)
   - Separate command for flexibility
   - Support: cards, story, locale

## Workflow

### Standard Flow

```bash
# 1. Translate to JSONL
uv run bgtrans cli=translate cli.input=test_source/test_card.json cli.dataset_type=cards

# 2. Apply JSONL to files
uv run bgtrans cli=apply cli.jsonl_path=outputs/2025-10-06/test_card.jsonl

# Or use convenience command (translate + apply)
uv run bgtrans cli=full cli.input=test_source/test_card.json
```

### Crash Recovery

If translation crashes:

```bash
# Resume from JSONL (skip already translated)
uv run bgtrans cli=translate cli.input=input.json cli.resume=true cli.output_jsonl=partial.jsonl
```

### Inspect Results

```bash
# Check JSONL contents
cat outputs/2025-10-06/test_card.jsonl | jq .

# Count successes/errors
grep -c '"translated_text": null' results.jsonl  # errors
grep -vc '"translated_text": null' results.jsonl  # successes
```

### Re-apply with Different Settings

```bash
# Translate once, apply multiple times
uv run bgtrans cli=apply cli.jsonl_path=results.jsonl cli.output_dir=output_v1/
uv run bgtrans cli=apply cli.jsonl_path=results.jsonl cli.output_dir=output_v2/
```

## Benefits

1. **Separation of Concerns**
   - Pipeline: Pure translation logic
   - Loaders/Rebuilders: File format handling
   - BatchTranslator: Orchestration

2. **Crash Recovery**
   - JSONL = append-only checkpoint
   - Resume flag skips completed items

3. **Flexibility**
   - Translate once, apply multiple times
   - Inspect/filter results before applying
   - Different output formats from same JSONL

4. **Testability**
   - Each component independently testable
   - No callback coupling

5. **Progress Visibility**
   - Real-time JSONL updates
   - `tqdm` progress bar
   - Clear success/error counts

## JSONL Format

Each line is a complete translation record:

```json
{
  "item_id": "01001.name",
  "en_text": "Roland Banks",
  "translated_text": "롤랜드 뱅크스",
  "text_type": "name",
  "source_file": "test_source/test_card.json",
  "dataset_type": "cards",
  "target_field": "name",
  "target_key": "01001",
  "error": null,
  "rag_refs": {"glossary": 2, "proper_nouns": 1},
  "metadata": {"card_code": "01001", "field": "name"}
}
```

All context needed for file reconstruction is included.

## Migration Path

### Phase 1: Parallel Operation (Current)
- New CLI commands: `cmd_translate`, `cmd_apply`
- Old commands remain functional
- Test with small datasets

### Phase 2: Gradual Adoption
- Update `src/cli/commands.py` to use new workflow
- Keep old code for compatibility

### Phase 3: Cleanup
- Remove old `_run_translation` logic
- Remove checkpoint callbacks
- Update all CLI commands

## Demo

```bash
# Load, translate, store to JSONL and apply in one run
uv run bgtrans cli=full cli.input=test_source/test_card.json
```

## Testing

```python
# Test loader
from src.translation.loaders import load_items
items = load_items("test_source/test_card.json", "cards")
assert len(items) > 0
assert items[0].metadata["dataset_type"] == "cards"

# Test pipeline
from src.translation.factory import build_translation_pipeline
pipeline = build_translation_pipeline(settings)
result = pipeline.translate_item(items[0])
assert result.translated_text or result.error

# Test store
from src.translation.result_store import ResultStore, StoredResult
store = ResultStore("test.jsonl")
stored = StoredResult.from_translation_result(
    result, en_text=items[0].text, text_type="name",
    source_file="test.json", dataset_type="cards",
    target_field="name", target_key="01001"
)
store.append(stored)
loaded = store.read_all()
assert len(loaded) == 1

# Test rebuilder
from src.translation.rebuilders import apply_results
apply_results("test.jsonl", "output/", "cards")
```

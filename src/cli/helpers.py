"""Helper functions for CLI operations."""


def show_help() -> None:
    """Show help message."""
    help_text = """
BGTrans - Board Game Translation Tool

Usage: uv run bgtrans [hydra overrides]

Commands (via cli= override):
  cli=quick cli.input="..." cli.reference=rules     Translate one text (rules|flavor|story|name)
  cli=translate cli.input=file.json                 Translate a file to JSONL (resumable)
      cli.fields=names                              Only the card name fields (run every document first)
      'cli.names_from=[out_dir]'                    Card names translated in other documents' result JSONL
  cli=apply cli.jsonl_path=results.jsonl            Write JSONL results back into the files
  cli=full cli.input=file.json                      translate + apply

Examples:
  uv run bgtrans cli=quick 'cli.input="[action]: Investigate."' cli.reference=rules
  uv run bgtrans cli=translate cli.input=cards.json cli.dataset_type=cards cli.resume=true
  uv run bgtrans llm=gemini cli=full cli.input=cards.json

Config overrides:
  llm=anthropic|gemini|openrouter|lm_studio|qwen_vllm|qwen_vllm_nothink
  llm.translate.reasoning_effort=low|medium|high
  ... (see config/*.yaml and docs/QUICKSTART.md)
"""
    print(help_text)

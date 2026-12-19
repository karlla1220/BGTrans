"""BGTrans - Main entry point.

Hydra-based CLI for board game translation.
Entry point: bgtrans command (via pyproject.toml) -> main()

Usage:
    uv run bgtrans [hydra overrides...]     # no overrides: show help

Examples:
    uv run bgtrans cli=quick 'cli.input="[action] Investigate."' cli.reference=rules
    uv run bgtrans cli=translate cli.input=test_source/test_card.json   # → JSONL (resumable)
    uv run bgtrans cli=apply cli.jsonl_path=outputs/<date>/test_card.jsonl
    uv run bgtrans cli=full cli.input=test_source/test_card.json        # translate + apply

All configuration via Hydra (config/*.yaml).
Command implementations in src/cli/commands.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.cli import run_quick, show_help
from src.config.settings import init_settings_from_hydra
from src.core.logging import get_logger

# Logger initialized after settings
logger = None

# Disable HuggingFace tokenizer parallelism warnings when forked
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Get absolute path to config directory
CONFIG_DIR = Path(__file__).parent / "config"


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entry point for BGTrans.

    All arguments are Hydra config overrides (examples in the module docstring).
    """
    global logger

    # Initialize global settings from Hydra config (ONCE, ALWAYS)
    settings = init_settings_from_hydra(cfg)

    # Initialize logger after settings
    logger = get_logger("main")

    logger.info("BGTrans initialized with Hydra config")
    logger.info(f"LLM Model: {settings.llm.translate.model_id}")
    logger.info(f"Temperature: {settings.llm.translate.temperature}")
    logger.info(f"Store: {settings.store.uri}")

    # Execute command based on Hydra CLI config
    command = settings.cli.command

    if command == "help":
        show_help()
    elif command == "quick":
        run_quick(cfg.cli)
    # JSONL-based workflow commands
    elif command == "translate":
        from src.cli.commands import cmd_translate
        cmd_translate(cfg.cli)
    elif command == "apply":
        from src.cli.commands import cmd_apply
        cmd_apply(cfg.cli)
    elif command == "full":
        from src.cli.commands import cmd_full
        cmd_full(cfg.cli)
    else:
        logger.error(f"Unknown command: {command}")
        show_help()


if __name__ == "__main__":
    main()

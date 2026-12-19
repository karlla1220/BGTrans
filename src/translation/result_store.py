"""
JSONL-based translation result storage.

Each translation result is immediately persisted to a JSONL file with full context
for later file reconstruction. This allows:
- Incremental progress tracking
- Crash recovery
- Independent file application
- Result inspection
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core.types import TranslationResult


@dataclass
class StoredResult:
    """
    Translation result with full context for file reconstruction.

    This contains everything needed to apply the translation back to source files:
    - Original text and translation
    - File location and type
    - Position within the file structure
    """

    # Core translation data
    item_id: str
    en_text: str
    translated_text: str | None
    text_type: str

    # File reconstruction context
    source_file: str  # Original source file path
    dataset_type: str  # 'cards', 'story', 'locale', etc.
    target_field: str  # Field name in JSON (e.g., 'name', 'text', 'flavor')
    target_key: str | None  # Key/code for locating the entry (e.g., card code)

    # Additional metadata
    error: str | None = None
    rag_refs: dict[str, int] | None = None
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_translation_result(
        cls,
        result: TranslationResult,
        *,
        en_text: str,
        text_type: str,
        source_file: str,
        dataset_type: str,
        target_field: str,
        target_key: str | None = None,
    ) -> StoredResult:
        """Create stored result from pipeline output with context."""
        return cls(
            item_id=result.item_id,
            en_text=en_text,
            translated_text=result.translated_text,
            text_type=text_type,
            source_file=source_file,
            dataset_type=dataset_type,
            target_field=target_field,
            target_key=target_key,
            error=result.error,
            rag_refs=result.rag_refs,
            metadata=result.metadata,
        )


class ResultStore:
    """
    Manages JSONL storage of translation results.

    Each result is written immediately (append-only), allowing:
    - Real-time progress visibility
    - Crash recovery (resume from last written line)
    - Post-processing without re-translation
    """

    def __init__(self, jsonl_path: Path) -> None:
        """
        Initialize result store.

        Args:
            jsonl_path: Path to JSONL file for storing results
        """
        self.jsonl_path = jsonl_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, result: StoredResult) -> None:
        """
        Append a single result to JSONL file.

        Args:
            result: Stored result with full context
        """
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False)
            f.write("\n")

    def read_all(self) -> list[StoredResult]:
        """
        Read all stored results from JSONL file.

        Returns:
            List of stored results in order
        """
        if not self.jsonl_path.exists():
            return []

        results = []
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    results.append(StoredResult(**data))
        return results

    def clear(self) -> None:
        """Delete the JSONL file to start fresh."""
        if self.jsonl_path.exists():
            self.jsonl_path.unlink()

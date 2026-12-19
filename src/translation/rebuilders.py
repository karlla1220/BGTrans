"""
File rebuilders - Apply JSONL translation results back to source files.

Each rebuilder:
- Reads stored results from JSONL
- Loads original source file
- Applies translations to appropriate fields
- Writes updated file
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src.translation.loaders import card_list
from src.translation.result_store import StoredResult


class CardsRebuilder:
    """Apply translation results to cards JSON file."""

    @staticmethod
    def apply(source_path: Path, output_path: Path, results: list[StoredResult]) -> None:
        """
        Apply translations to cards JSON.

        Args:
            source_path: Original cards JSON file
            output_path: Where to write translated cards
            results: Stored results for this file
        """
        # Load original cards
        with source_path.open(encoding="utf-8") as f:
            doc = json.load(f)
        cards = card_list(doc)  # same list object, so edits land in doc

        # Build lookup: card_code -> field -> translation
        translations: dict[str, dict[str, str]] = defaultdict(dict)
        for result in results:
            if result.translated_text and result.target_key:
                translations[result.target_key][result.target_field] = result.translated_text

        # Apply translations (directly replace original fields)
        translated_count = 0
        for card in cards:
            card_code = card.get("code")
            if not card_code or card_code not in translations:
                continue

            card_translations = translations[card_code]
            for field, translation in card_translations.items():
                # Directly replace the original field with translation
                card[field] = translation
                translated_count += 1

        # Write result
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

        print(f"Applied {translated_count} translations to {len(cards)} cards → {output_path}")


class StoryRebuilder:
    """Apply translation results to story JSON file."""

    @staticmethod
    def apply(source_path: Path, output_path: Path, results: list[StoredResult]) -> None:
        """
        Apply translations to story JSON.

        Args:
            source_path: Original story JSON file
            output_path: Where to write translated story
            results: Stored results for this file
        """
        # Load original story
        with source_path.open(encoding="utf-8") as f:
            story_data = json.load(f)

        # Build lookup: entry_id -> field -> translation
        translations: dict[str, dict[str, str]] = defaultdict(dict)
        for result in results:
            if result.translated_text and result.target_key:
                translations[result.target_key][result.target_field] = result.translated_text

        # Apply translations (directly replace original fields)
        translated_count = 0
        for entry in story_data:
            entry_id = entry.get("id")
            if entry_id and entry_id in translations:
                for field, translation in translations[entry_id].items():
                    entry[field] = translation
                    translated_count += 1

        # Write result
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(story_data, f, ensure_ascii=False, indent=2)

        print(f"Applied {translated_count} translations to {len(story_data)} entries → {output_path}")


class LocaleRebuilder:
    """Apply translation results to locale JSON file."""

    @staticmethod
    def apply(source_path: Path, output_path: Path, results: list[StoredResult]) -> None:
        """
        Apply translations to locale JSON.

        Args:
            source_path: Original locale JSON file
            output_path: Where to write translated locale
            results: Stored results for this file
        """
        # Load original locale (can be empty for new locale)
        if source_path.exists():
            with source_path.open(encoding="utf-8") as f:
                locale_data = json.load(f)
        else:
            locale_data = {}

        # Apply translations
        translated_count = 0
        for result in results:
            if result.translated_text:
                locale_data[result.target_field] = result.translated_text
                translated_count += 1

        # Write result
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(locale_data, f, ensure_ascii=False, indent=2)

        print(f"Applied {translated_count} translations to locale → {output_path}")


def apply_results(
    jsonl_path: Path,
    output_dir: Path | None = None,
    dataset_type: str | None = None,
) -> None:
    """
    Apply stored results from JSONL to original files.

    Args:
        jsonl_path: Path to JSONL file with stored results
        output_dir: Output directory (defaults to 'translated/')
        dataset_type: Explicit type, or None to detect from results

    Raises:
        ValueError: If results are empty or dataset type cannot be determined
    """
    from src.translation.result_store import ResultStore

    # Load results
    store = ResultStore(jsonl_path)
    results = store.read_all()

    if not results:
        raise ValueError(f"No results found in {jsonl_path}")

    # Group results by source file
    by_file: dict[str, list[StoredResult]] = defaultdict(list)
    for result in results:
        by_file[result.source_file].append(result)

    # Determine dataset type if not provided
    if dataset_type is None:
        dataset_type = results[0].dataset_type

    # Default output directory
    if output_dir is None:
        output_dir = Path("translated")

    # Apply to each source file
    for source_file, file_results in by_file.items():
        source_path = Path(source_file)
        output_path = output_dir / source_path.name

        # Apply based on dataset type
        if dataset_type == "cards":
            CardsRebuilder.apply(source_path, output_path, file_results)
        elif dataset_type == "story":
            StoryRebuilder.apply(source_path, output_path, file_results)
        elif dataset_type == "locale":
            LocaleRebuilder.apply(source_path, output_path, file_results)
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")

    print(f"\n✓ Applied translations from {jsonl_path} to {len(by_file)} file(s)")

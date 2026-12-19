"""
Integration tests for JSONL-based translation workflow.

Tests the complete flow:
1. Load items from file
2. Translate through pipeline
3. Store to JSONL
4. Apply to output file

번역 모델과 검색은 가짜를 쓴다(흐름만 본다). 실제 모델로 돌리는 확인은 `bgtrans cli=full`로 한다.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from src.config.settings import get_settings, init_settings_with_defaults
from src.core.games import game_data_dir
from src.core.types import RAGContext
from src.translation.batch import BatchTranslator
from src.translation.factory import build_translation_pipeline
from src.translation.loaders import CardsLoader, load_items
from src.translation.models import TranslationOutput
from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.selector import PromptSelector
from src.translation.rebuilders import CardsRebuilder
from src.translation.result_store import ResultStore, StoredResult

# 전처리가 실제 특성·고유명사 큐레이션을 읽는다. 저장소에는 없고 games/ahlcg/scripts/bootstrap.sh가 만든다
pytestmark = pytest.mark.skipif(
    not (game_data_dir() / "traits.json").exists(), reason="게임 데이터가 없다: bootstrap.sh를 먼저 돌린다"
)


class EmptyRetriever:
    def retrieve(self, text, text_type, metadata=None, *, exclude_ids=()) -> RAGContext:
        return RAGContext()


def echo_agent(*, prompt_components, source_text, validation_context):
    return TranslationOutput(translated_text=f"TL::{source_text}", reasoning=None)


def stub_pipeline():
    """설정을 기본값으로 초기화하고, 번역 모델과 검색을 가짜로 바꾸고 조각 선택은 끈 파이프라인."""
    init_settings_with_defaults()
    settings = get_settings()
    registry = PromptBuilder(templates_dir=settings.paths.templates_dir).registry
    return build_translation_pipeline(
        settings,
        translation_agent=echo_agent,
        prompt_selector=PromptSelector(registry, client=None),
        retriever=EmptyRetriever(),
    )


@pytest.fixture
def temp_dir():
    """Provide temporary directory for test outputs."""
    with TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_result_store(temp_dir):
    """Test JSONL storage and retrieval."""
    jsonl_path = temp_dir / "test.jsonl"
    store = ResultStore(jsonl_path)

    # Create test result
    result = StoredResult(
        item_id="test.name",
        en_text="Test Card",
        translated_text="테스트 카드",
        text_type="name",
        source_file="test.json",
        dataset_type="cards",
        target_field="name",
        target_key="test",
    )

    # Append and read back
    store.append(result)
    loaded = store.read_all()

    assert len(loaded) == 1
    assert loaded[0].item_id == "test.name"
    assert loaded[0].translated_text == "테스트 카드"


def test_cards_loader():
    """Test loading items from cards JSON."""
    # Use actual test file
    source_path = Path("test_source/test_card.json")
    if not source_path.exists():
        pytest.skip("Test file not found")

    items = CardsLoader.load(source_path)

    assert len(items) > 0
    assert all(item.metadata["dataset_type"] == "cards" for item in items)
    assert all(item.metadata["source_file"] == str(source_path) for item in items)


def test_load_items_inference():
    """Test dataset type inference from filename."""
    # Cards
    cards_path = Path("test_source/test_card.json")
    if cards_path.exists():
        items = load_items(cards_path)
        assert len(items) > 0
        assert items[0].metadata["dataset_type"] == "cards"


@pytest.mark.integration
def test_full_workflow(temp_dir):
    """Test complete JSONL workflow end-to-end."""
    source_path = Path("test_source/test_card.json")
    if not source_path.exists():
        pytest.skip("Test file not found")

    jsonl_path = temp_dir / "results.jsonl"
    output_path = temp_dir / "output.json"

    # Step 1: Load items
    items = CardsLoader.load(source_path)
    # Use only first 2 items for speed
    items = items[:2]

    # Step 2: Build pipeline
    pipeline = stub_pipeline()

    # Step 3: Translate to JSONL
    result_store = ResultStore(jsonl_path)
    batch_translator = BatchTranslator(pipeline, result_store)
    batch_translator.translate_batch(items)

    # Verify JSONL was created
    assert jsonl_path.exists()
    results = result_store.read_all()
    assert len(results) == 2
    assert all(r.translated_text.startswith("TL::") for r in results)

    # Step 4: Apply to output
    CardsRebuilder.apply(source_path, output_path, results)

    # Verify output file
    assert output_path.exists()

    # Verify translations were applied to original fields (not _ko fields)
    with output_path.open(encoding="utf-8") as f:
        output_cards = json.load(f)

    # Check that original field was replaced (not _ko added)
    for card in output_cards:
        if card.get("code") in [r.target_key for r in results]:
            # Original field should be replaced with translation
            for result in results:
                if result.target_key == card.get("code"):
                    assert card.get(result.target_field) == result.translated_text
                    # Should NOT have _ko suffix field
                    assert f"{result.target_field}_ko" not in card


@pytest.mark.integration
def test_resume_functionality(temp_dir):
    """Test crash recovery with resume flag."""
    source_path = Path("test_source/test_card.json")
    if not source_path.exists():
        pytest.skip("Test file not found")

    jsonl_path = temp_dir / "results.jsonl"

    # Load items
    items = CardsLoader.load(source_path)[:3]

    pipeline = stub_pipeline()
    result_store = ResultStore(jsonl_path)

    # First run: translate 2 items
    batch_translator = BatchTranslator(pipeline, result_store)
    batch_translator.translate_batch(items[:2])

    assert len(result_store.read_all()) == 2

    # Second run: resume (should add 1 more)
    batch_translator.translate_batch(items, resume=True)

    assert len(result_store.read_all()) == 3

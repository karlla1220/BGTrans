"""
Batch translation orchestration with JSONL-based progress tracking.

Responsibilities:
- Iterate over TranslationItems
- Feed items to pipeline one-by-one
- Store each result immediately to JSONL
- Progress reporting via tqdm
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic_ai.exceptions import UnexpectedModelBehavior
from tqdm import tqdm

from src.core.types import TranslationItem, TranslationResult
from src.translation.loaders import CARD_FIELDS
from src.translation.pipeline import NAME_FIELDS, TranslationPipeline
from src.translation.result_store import ResultStore, StoredResult


def with_card_name(
    item: TranslationItem,
    names: dict[str, str],
    document_names: dict[str, str] | None = None,
    document_tm: list[dict] | None = None,
    card_done: dict[str, dict[str, str]] | None = None,
) -> TranslationItem:
    """같은 문서에서 먼저 번역한 것을 붙인 항목: 이 카드 이름 번역(`card.name_translation`, 없을 때만), 문서의 카드 이름
    전체(`document_card_names`, 영어 → 번역), 문서 안 TM 후보(`document_tm`: 이름 칸이 아닌 번역 결과),
    같은 카드에서 먼저 번역한 칸(`card.translated`: {칸: 번역}, `card_done[카드 코드]`)."""
    card = item.metadata.get("card")
    key = item.metadata.get("target_key")
    meta = dict(item.metadata)
    if card and not card.get("name_translation") and key in names:
        meta["card"] = {**card, "name_translation": names[key]}
    if card and card_done and card_done.get(key):  # 같은 카드에서 먼저 번역한 칸(문맥 칸에 보인다)
        meta["card"] = {**meta["card"], "translated": dict(card_done[key])}
    if document_names:
        meta["document_card_names"] = dict(document_names)
    if document_tm:
        meta["document_tm"] = list(document_tm)
    if meta == item.metadata:
        return item
    return TranslationItem(id=item.id, text=item.text, text_type=item.text_type, metadata=meta)


def official_doc_tm(items: list[TranslationItem]) -> list[dict]:
    """문서 안 카드의 공식 번역을 문서 안 TM 후보로: 각 카드의 `card.official`({칸: 번역}, 영어는 `card.body`의 같은 칸)과
    번역할 칸이 없는 같은 문서 카드의 공식 번역(`card.document_official`: [{code, field, en, target}])."""
    text_type = dict(CARD_FIELDS)
    rows: dict[str, dict] = {}
    for item in items:
        card = item.metadata.get("card") or {}
        for x in card.get("document_official") or ():
            row = doc_tm_row(
                f"{x['code']}.{x['field']}#official",
                x["en"],
                x["target"],
                text_type.get(x["field"]),
                x["field"],
            )
            if row:
                rows[row["item_id"]] = row
        for field, ko in (card.get("official") or {}).items():
            en = (card.get("body") or {}).get(field)
            row = doc_tm_row(
                f"{card.get('code')}.{field}#official", en, ko, text_type.get(field), field
            )
            if en and row:
                rows[row["item_id"]] = row
    return list(rows.values())


def doc_tm_row(item_id, en, target, text_type, target_field) -> dict | None:
    """문서 안 TM 후보 한 행. 이름·특성 칸과 번역이 없는 것은 넣지 않는다."""
    if not target or target_field in NAME_FIELDS or target_field == "traits":
        return None
    return {"item_id": item_id, "en": en, "target": target, "text_type": text_type}


def load_known_names(
    paths: Iterable[Path], exclude: Path | None = None
) -> tuple[dict[str, str], int]:
    """다른 문서에서 번역한 카드 이름(영어 → 번역): 결과 JSONL(폴더면 그 안의 `*.jsonl`)의 이름 칸.

    같은 영어 이름이 파일마다 다르게 번역됐으면 경로 순서로 먼저 읽은 값을 쓴다. 반환: (이름, 갈린 이름 수).
    `exclude`(지금 쓰는 결과 파일)는 읽지 않는다(같은 문서 이름은 이어 하기에서 따로 읽는다)."""
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    names: dict[str, str] = {}
    split: set[str] = set()
    for f in files:
        if exclude is not None and f.resolve() == exclude.resolve():
            continue
        for r in ResultStore(f).read_all():
            if r.target_field in NAME_FIELDS and r.translated_text:
                if r.en_text in names and names[r.en_text] != r.translated_text:
                    split.add(r.en_text)
                names.setdefault(r.en_text, r.translated_text)
    return names, len(split)


class BatchTranslator:
    """
    Orchestrates batch translation with incremental JSONL storage.

    Each item is:
    1. Translated via pipeline
    2. Immediately stored to JSONL with full context
    3. Progress updated

    This allows:
    - Real-time progress visibility
    - Crash recovery (resume from JSONL)
    - Post-processing without re-translation
    """

    def __init__(
        self,
        pipeline: TranslationPipeline,
        result_store: ResultStore,
    ) -> None:
        """
        Initialize batch translator.

        Args:
            pipeline: Translation pipeline for single-item processing
            result_store: JSONL store for incremental result saving
        """
        self.pipeline = pipeline
        self.result_store = result_store

    def translate_batch(
        self,
        items: list[TranslationItem],
        *,
        resume: bool = True,
        known_names: dict[str, str] | None = None,
        names_only: bool = False,
    ) -> None:
        """
        Translate a batch of items with incremental JSONL storage.

        Args:
            items: List of items to translate
            resume: If True, skip items already in JSONL (default: True)
            known_names: 다른 문서에서 번역한 카드 이름(영어 → 번역, `load_known_names`). 이 문서의 이름이 덮는다.
                확정·공식 고유명사는 전처리에서 이것보다 앞선다
            names_only: 이름 칸만 번역한다(이름 먼저 돌리기: 모든 문서의 이름을 먼저 만들어 서로 넘기려고)

        Note:
            Each result is written immediately to JSONL.
            Final file reconstruction happens separately via rebuilders.
        """
        # 같은 문서(파일)의 카드 이름 번역: 이름 칸이 먼저 번역되면 그 카드의 다른 칸 프롬프트에 넣는다
        names: dict[str, str] = {}
        card_done: dict[str, dict[str, str]] = {}  # 카드 코드 → {칸: 번역}(이름 칸 제외)
        document_names: dict[str, str] = dict(
            known_names or {}
        )  # 이름 칸 원문 → 번역(다른 문서 것 위에 이 문서 것)
        if names_only:
            items = [item for item in items if item.metadata.get("target_field") in NAME_FIELDS]
        document_tm: list[dict] = official_doc_tm(
            items
        )  # 문서 안 TM 후보: 공식 번역 + 이름·특성 칸이 아닌 번역 결과
        # Resume: skip already translated items
        if resume:
            stored_results = self.result_store.read_all()
            names.update(
                {
                    r.target_key: r.translated_text
                    for r in stored_results
                    if r.target_field == "name" and r.target_key
                }
            )
            for r in stored_results:
                if r.translated_text and r.target_key and r.target_field not in NAME_FIELDS:
                    card_done.setdefault(r.target_key, {})[r.target_field] = r.translated_text
            document_names.update(
                {
                    r.en_text: r.translated_text
                    for r in stored_results
                    if r.target_field in NAME_FIELDS
                }
            )
            document_tm += [doc_tm_row(r.item_id, r.en_text, r.translated_text, r.text_type, r.target_field)
                            for r in stored_results]  # fmt: skip
            document_tm = [x for x in document_tm if x]
            existing_ids = {r.item_id for r in stored_results}
            items = [item for item in items if item.id not in existing_ids]
            if not items:
                print("All items already translated (found in JSONL)")
                return
            print(f"Resuming: {len(items)} items remaining")

        # Translate with progress bar
        success_count = 0

        with tqdm(total=len(items), desc="Translating") as pbar:
            for item in items:
                # Translate single item (raises exception on failure)
                # 이미 정해진 이름(다른 문서 결과·이 문서 앞쪽)은 다시 번역하지 않는다: 문서마다 표기가 갈리지 않게.
                # 확정·공식 사전에 있는 이름은 파이프라인이 바로 옮기므로(direct=proper_noun) 그쪽으로 보낸다
                known = getattr(self.pipeline, "confirmed_name", lambda _t: None)
                reuse = (
                    document_names.get(item.text)
                    if item.metadata.get("target_field") in NAME_FIELDS and not known(item.text)
                    else None
                )
                try:
                    result = (
                        TranslationResult(
                            item_id=item.id,
                            translated_text=reuse,
                            text_type=item.text_type,
                            metadata={**item.metadata, "direct": "document_name"},
                        )  # fmt: skip
                        if reuse
                        else self.pipeline.translate_item(
                            with_card_name(item, names, document_names, document_tm, card_done)
                        )
                    )
                except UnexpectedModelBehavior as e:
                    # 모델이 응답을 내지 않은 항목(안전 분류기의 거절 등)은 오류로 남기고 다음 항목으로 간다.
                    # 내보내기(`games/ahlcg/scripts/export_card_overrides.py`)는 오류 항목이 있으면 멈추므로 조용히 빠지지 않는다
                    result = TranslationResult(item_id=item.id, translated_text=None, text_type=item.text_type,
                                               error=f"{type(e).__name__}: {e}", metadata=dict(item.metadata))  # fmt: skip
                if (
                    result.translated_text
                    and item.metadata.get("target_field") == "name"
                    and item.metadata.get("target_key")
                ):
                    names[item.metadata["target_key"]] = result.translated_text
                if result.translated_text and item.metadata.get("target_field") in NAME_FIELDS:
                    document_names[item.text] = result.translated_text
                elif result.translated_text and item.metadata.get("target_key"):
                    card_done.setdefault(item.metadata["target_key"], {})[
                        item.metadata["target_field"]
                    ] = result.translated_text
                row = doc_tm_row(item.id, item.text, result.translated_text, result.text_type,
                                 item.metadata.get("target_field"))  # fmt: skip
                if row:
                    document_tm.append(row)

                # Store immediately with full context
                stored = StoredResult.from_translation_result(
                    result,
                    en_text=item.text,
                    text_type=item.text_type,
                    source_file=item.metadata.get("source_file", "unknown"),
                    dataset_type=item.metadata.get("dataset_type", "unknown"),
                    target_field=item.metadata.get("target_field", "unknown"),
                    target_key=item.metadata.get("target_key"),
                )
                self.result_store.append(stored)

                # Update progress
                success_count += 1
                pbar.set_postfix_str(f"✓ {item.id} | {success_count} items")
                pbar.update(1)

        print(f"\n✓ Translation complete: {success_count} items translated")
        print(f"Results saved to: {self.result_store.jsonl_path}")

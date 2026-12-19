"""CLI command implementations.

Each function implements a specific CLI command (quick, translate, apply, full).
Called from main.py's Hydra entry point.
"""

from __future__ import annotations

from omegaconf import DictConfig

from src.config.settings import get_settings
from src.core.logging import get_logger
from src.translation.factory import build_translation_pipeline


def _get_logger():
    """Lazy logger initialization to avoid settings dependency on import."""
    return get_logger(__name__)


def run_quick(cli_cfg: DictConfig) -> None:
    """Run quick translation command.

    Args:
        cli_cfg: Hydra CLI config with fields:
            - input: text to translate
            - reference: text type (rules|flavor|story|name)
    """
    logger = _get_logger()
    text = cli_cfg.input
    text_type = cli_cfg.reference or "rules"

    logger.info(f"Quick translate: {text} (type={text_type})")

    pipeline = build_translation_pipeline(get_settings())
    result = pipeline(
        source_text=text,
        metadata={"id": "adhoc"},
        hint_type=text_type,
    )

    print(f"\n{result.translated_text}\n")
    logger.info(f"Translation result: {result.translated_text}")


# ============================================================================
# JSONL-based Workflow Commands (New)
# ============================================================================


def cmd_translate(cfg: DictConfig) -> None:
    """
    Translate items from file and store results in JSONL.

    Args:
        cfg: Hydra config with:
            - input: Path to source file (required)
            - dataset_type: 'cards', 'story', 'locale', or None to infer
            - output_jsonl: Path to output JSONL (optional)
            - resume: Skip already translated items (default: False)

    Example:
        uv run bgtrans cli=translate cli.input=test_source/test_card.json
        uv run bgtrans cli=translate cli.input=story.json cli.dataset_type=story
        uv run bgtrans cli=translate cli.input=input.json cli.resume=true
    """
    import threading
    import traceback
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime
    from pathlib import Path

    from src.translation.batch import BatchTranslator, load_known_names
    from src.translation.factory import with_own_agents
    from src.translation.loaders import load_items
    from src.translation.result_store import ResultStore

    settings = get_settings()
    source_path = Path(cfg.input)

    if not source_path.exists():
        raise FileNotFoundError(f"Input file not found: {source_path}")

    order = cfg.get("order") or "card"
    if order not in ("card", "card_side", "field"):
        raise ValueError(f"cli.order must be card, card_side or field, got {order!r}")
    if cfg.get("fields") not in (None, "all", "names"):
        raise ValueError(f"cli.fields must be all or names, got {cfg.get('fields')!r}")
    names_only = cfg.get("fields") == "names"
    resume = cfg.get("resume", False)
    dataset_type = cfg.get("dataset_type")

    # 폴더 입력: 안의 문서(*.json, summary.json 제외)를 이름 순서로 한 프로세스에서 차례로 번역한다.
    # 결과는 cli.output_dir/<문서>.jsonl. 앞 문서에서 정한 이름이 뒤 문서로 넘어간다(이름 단계를 순서대로 돌릴 때)
    if source_path.is_dir():
        if not cfg.get("output_dir"):
            raise ValueError("cli.output_dir is required when cli.input is a directory")
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # cli.glob(기본 *.json)으로 하위 폴더 문서도 한 번에 받는다(예: */input/*.json). 결과는 같은 상대 경로
        jobs = []
        for f in sorted(source_path.glob(cfg.get("glob") or "*.json")):
            if f.name == "summary.json":
                continue
            out = out_dir / f.relative_to(source_path).with_suffix(".jsonl")
            out.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((f, out))
    else:
        output_jsonl = cfg.get("output_jsonl")
        if output_jsonl is None:
            output_dir = Path("outputs") / datetime.now().strftime("%Y-%m-%d")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_jsonl = str(output_dir / f"{source_path.stem}.jsonl")
        jobs = [(source_path, Path(output_jsonl))]

    print("Building translation pipeline...")
    pipeline = build_translation_pipeline(settings)
    known_names: dict[str, str] = {}
    if names_from := cfg.get("names_from"):
        known_names, split = load_known_names(
            [Path(p) for p in names_from], exclude=jobs[0][1] if len(jobs) == 1 else None
        )
        print(
            f"Card names from other documents: {len(known_names)} (translated differently: {split})"
        )

    workers = int(cfg.get("workers") or 1)
    if workers > 1:
        # 동시 실행: 파이프라인 캐시(OrderedDict)는 스레드 사이에 안전하지 않아 끈다(같은 이름은 재사용으로 처리된다)
        pipeline.settings.cache.pipeline.size = 0
    lock = threading.Lock()
    local = threading.local()

    def thread_pipeline():
        """스레드마다 번역·지침 선택 에이전트만 따로 둔다(비동기 클라이언트가 처음 쓴 이벤트 루프에 묶여, 스레드끼리
        나눠 쓰면 'bound to a different event loop'로 멈춘다). 검색기·전처리 사전·프롬프트 템플릿은 공유한다
        (스레드마다 다시 만들거나 사이클마다 프로세스를 띄우면 DB와 사전이 여러 벌 올라가 메모리가 모자란다)."""
        if workers == 1:
            return pipeline
        if not hasattr(local, "pipeline"):
            local.pipeline = with_own_agents(pipeline, settings)
        return local.pipeline

    def run_one(n: int, src: Path, jsonl_path: Path) -> None:
        items = load_items(src, dataset_type)
        if order == "field":
            from src.translation.loaders import by_field

            items = by_field(items)
        elif order == "card_side":
            from src.translation.loaders import by_side

            items = by_side(items)
        print(
            f"[{n}/{len(jobs)}] {src.name}: {len(items)} items (order: {order})"
            + (" (names only)" if names_only else "")
        )
        with lock:
            seed = dict(known_names)
        BatchTranslator(thread_pipeline(), ResultStore(jsonl_path)).translate_batch(
            items, resume=resume, known_names=seed, names_only=names_only
        )
        # 이 문서에서 정한 이름을 다음 문서로(이미 있던 이름은 덮지 않는다: 먼저 정한 이름이 이긴다)
        decided = load_known_names([jsonl_path])[0]
        with lock:
            for name, tgt in decided.items():
                known_names.setdefault(name, tgt)

    if workers == 1:
        for n, (src, jsonl_path) in enumerate(jobs, 1):
            run_one(n, src, jsonl_path)
    else:
        # 문서 단위 동시 실행(cli.workers개). 문서 안은 순서대로다. 한 문서가 실패해도 나머지는 끝까지 돌리고,
        # 실패한 문서를 모아 마지막에 멈춘다(이어 하기로 그 문서만 다시 돌린다)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_one, n, src, out): src for n, (src, out) in enumerate(jobs, 1)
            }
            failed = [
                (futures[f].name, f.exception()) for f in as_completed(futures) if f.exception()
            ]
        if failed:
            for name, exc in failed:
                print(f"FAILED {name}: {type(exc).__name__}: {exc}")
                print("".join(traceback.format_exception(exc)))
            raise RuntimeError(
                f"{len(failed)} of {len(jobs)} documents failed: {[n for n, _ in failed]}"
            )


def cmd_apply(cfg: DictConfig) -> None:
    """
    Apply stored JSONL results to files.

    Args:
        cfg: Hydra config with:
            - jsonl_path: Path to JSONL file with results (required)
            - output_dir: Output directory (default: translated/)
            - dataset_type: Dataset type, or None to detect from JSONL

    Example:
        uv run bgtrans cli=apply cli.jsonl_path=outputs/2025-10-06/test_card.jsonl
        uv run bgtrans cli=apply cli.jsonl_path=results.jsonl cli.output_dir=my_output/
    """
    from pathlib import Path

    from src.translation.rebuilders import apply_results

    jsonl_path = Path(cfg.jsonl_path)

    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    output_dir = cfg.get("output_dir")
    output = Path(output_dir) if output_dir else Path("translated")

    dataset_type = cfg.get("dataset_type")

    print(f"Applying results from {jsonl_path} to {output}/...")
    apply_results(jsonl_path, output, dataset_type)


def cmd_full(cfg: DictConfig) -> None:
    """
    Convenience command: translate + apply in one step.

    Args:
        cfg: Hydra config with:
            - input: Path to source file (required)
            - dataset_type: Dataset type, or None to infer
            - output_dir: Output directory (default: translated/)

    Example:
        uv run bgtrans cli=full cli.input=test_source/test_card.json
        uv run bgtrans cli=full cli.input=story.json cli.dataset_type=story cli.output_dir=out/
    """
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    # Translate to temp JSONL
    with NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
        tmp_jsonl = tmp.name

    try:
        # Create temporary config for translate
        from omegaconf import OmegaConf

        translate_cfg = OmegaConf.create(
            {
                "input": cfg.input,
                "dataset_type": cfg.get("dataset_type"),
                "output_jsonl": tmp_jsonl,
                "resume": False,
            }
        )
        cmd_translate(translate_cfg)

        # Create config for apply
        apply_cfg = OmegaConf.create(
            {
                "jsonl_path": tmp_jsonl,
                "output_dir": cfg.get("output_dir"),
                "dataset_type": cfg.get("dataset_type"),
            }
        )
        cmd_apply(apply_cfg)
    finally:
        # Clean up temp file
        Path(tmp_jsonl).unlink(missing_ok=True)

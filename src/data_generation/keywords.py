import json
from pathlib import Path
from typing import Any

import click

from src.core.games import game_data_dir

# 특성 큐레이션 파일(저장소 games/<game>/data/, docs/DATA.md). 능력 키워드는 games/<game>/data/ability_keywords.json.
KEYWORDS_FILE = game_data_dir() / "traits.json"


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise click.ClickException(f"파일이 없습니다: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _save(path: Path, data: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


CURATED_FLAG = "__CURATED__"


def _is_curated(val: Any) -> bool:
    """큐레이션이 완료된 리스트인지 확인 (마지막 원소가 플래그)"""
    return isinstance(val, list) and len(val) > 0 and val[-1] == CURATED_FLAG


def _get_keyword_value(val: Any) -> str:
    """키워드 값 추출 (리스트의 첫 번째 원소)"""
    if isinstance(val, list) and len(val) > 0:
        # 큐레이션된 경우 첫 번째 원소 반환
        if _is_curated(val):
            return val[0] if len(val) > 1 else ""
        # 큐레이션 안 된 경우도 첫 번째 원소 반환
        return val[0]
    if isinstance(val, str):
        # 레거시 문자열 데이터 처리
        return val
    return ""


def approve_certain(data: list[dict[str, Any]], lang: str) -> list[tuple[str, str]]:
    """생성 결과가 확신(`confidence: certain`)인 확정 전 항목을 1순위로 확정한다. (영어, 확정값) 목록을 돌려준다."""
    done = []
    for item in data:
        val = item.get("translations", {}).get(lang)
        gen = item.get("metadata", {}).get("generated", {}).get(lang) or {}
        if not isinstance(val, list) or _is_curated(val) or gen.get("confidence") != "certain":
            continue
        best = gen["best"]
        item["translations"][lang] = [best] + [v for v in val if v != best] + [CURATED_FLAG]
        done.append((item["source_text"], best))
    return done


def _curate_impl(
    lang: str, dry_run: bool, path: Path = Path(KEYWORDS_FILE), approve: bool = False
) -> None:
    """리스트로 남아있는 후보를 인터랙티브하게 확정한다.

    - 모든 키워드는 리스트로 저장
    - 리스트 첫 번째 값이 실제 사용될 값
    - 큐레이션 완료 시 리스트 마지막에 CURATED_FLAG 추가
    """
    data = _load(path)
    if not data:
        click.echo("❌ 데이터가 없습니다.")
        return
    if approve:
        done = approve_certain(data, lang)
        for en, val in done:
            click.echo(f"  ✔ {en} → {val}")
        click.echo(
            f"확신 항목 {len(done)}개를 1순위로 확정{'(미리보기)' if dry_run else ''}했습니다."
        )
        if not dry_run and done:
            _save(path, data)

    # 대상 필터 (큐레이션 안 된 것만)
    targets = []
    for idx, item in enumerate(data):
        tr = item.get("translations", {})
        val = tr.get(lang)

        # 큐레이션이 필요한 경우 (리스트가 없거나, 큐레이션 안 된 리스트)
        if val is None or (isinstance(val, list) and not _is_curated(val)):
            if isinstance(val, list) and len(val) > 1:
                priority = 1  # 선택지가 많은 것 우선
            else:
                priority = 2  # 선택지가 적거나 없는 것
            targets.append((idx, item, priority))

    if not targets:
        click.echo("✅ 큐레이션이 필요한 항목이 없습니다.")
        return

    # 우선순위별로 그룹화
    from collections import defaultdict

    groups = defaultdict(list)
    for idx, item, priority in targets:
        groups[priority].append((idx, item))

    total_processed = 0

    # 우선순위 1, 2 순으로 처리
    for priority in [1, 2]:
        group_targets = groups.get(priority, [])
        if not group_targets:
            continue

        click.echo(f"\n{'=' * 60}")
        click.echo(f"우선순위 {priority} 처리 (총 {len(group_targets)}개)")
        click.echo(f"{'=' * 60}")

        for pos, (idx, item) in enumerate(group_targets):
            tr = item["translations"]
            en_kw = tr.get("en", item.get("source_text", ""))
            val = tr.get(lang)

            # 기존 선택지 추출
            options = []
            if isinstance(val, list):
                options = [v for v in val if v != CURATED_FLAG]

            click.echo(f"\n{'#' * 60}")
            click.echo(f"[{pos + 1}/{len(group_targets)}] EN: {en_kw}")
            # 후보마다 공식 카드 득표(metadata.votes)와 생성 결과의 추천·근거(games/ahlcg/scripts/propose_term_translations.py)
            meta = item.get("metadata", {})
            votes = meta.get("votes", {}).get(lang, {})
            gen = meta.get("generated", {}).get(lang) or {}
            reasons = {c.get("term"): c.get("reason", "") for c in gen.get("candidates", [])}
            for kind, overlap in (
                ("이미 쓰이는 용어", gen.get("collisions")),
                ("고유명사", gen.get("proper_noun_overlap")),
            ):
                if overlap:
                    click.echo(f"     ⚠ {kind}와 같음: {overlap}")
            for note in gen.get("review", []):
                click.echo(f"     ⚠ {note}")
            if gen and gen.get("best") not in options:
                options.append(gen["best"])

            if not options:
                click.echo("번역 후보가 없습니다.")
            for i, opt in enumerate(options, start=1):
                tags = [f"공식 {votes[opt]}장"] if opt in votes else []
                if opt == gen.get("best"):
                    conf = {"certain": "확실", "ambiguous": "모호"}.get(gen.get("confidence"))
                    tags.append(f"★추천, {conf}" if conf else "★추천")
                click.echo(f"  {i}. {opt}" + (f"  ({', '.join(tags)})" if tags else ""))
                if reasons.get(opt):
                    click.echo(f"       {reasons[opt]}")
            click.echo("  e. (직접 입력)")
            click.echo("  0. (비워두기)")
            click.echo("  s. (영문 그대로)")

            # 사용자 입력 받기
            while True:
                best_no = str(options.index(gen["best"]) + 1) if gen.get("best") in options else "1"
                choice = click.prompt("선택", default=best_no if options else "s")

                selected_value = None
                is_real_curation = False  # 실제 큐레이션 여부 (플래그 추가 여부 결정)

                if choice == "s":
                    selected_value = en_kw
                    is_real_curation = False  # 영문 그대로는 큐레이션 아님
                    break
                elif choice == "e":
                    selected_value = click.prompt("직접 입력", default="")
                    is_real_curation = True  # 직접 입력은 명확한 큐레이션
                    break
                elif choice == "0":
                    selected_value = ""
                    is_real_curation = False  # 비워두기는 큐레이션 아님
                    break
                elif choice.isdigit():
                    n = int(choice)
                    if options and 1 <= n <= len(options):
                        selected_value = options[n - 1]
                        is_real_curation = True  # 선택지 선택은 명확한 큐레이션
                        break
                    else:
                        click.echo("❌ 잘못된 번호입니다.")
                        continue
                else:
                    click.echo("❌ 잘못된 입력입니다. 1..N, 0, e, s 중 선택하세요.")
                    continue

            # 리스트로 저장
            # - 첫 번째 = 선택값
            # - 나머지 = 원래 후보들
            # - 마지막 = 플래그 (실제 큐레이션된 경우만)
            new_list = [selected_value] + [opt for opt in options if opt != selected_value]
            if is_real_curation:
                new_list.append(CURATED_FLAG)

            tr[lang] = new_list

            if not dry_run:
                data[idx]["translations"] = tr
                _save(path, data)
                if is_real_curation:
                    click.echo(f"✅ 저장 완료 (큐레이션됨): {selected_value}")
                else:
                    click.echo(
                        f"⚠️  저장 완료 (미완료): {selected_value} - 나중에 다시 큐레이션 필요"
                    )
            else:
                status = "큐레이션됨" if is_real_curation else "미완료"
                click.echo(f"🔍 [DRY-RUN] 선택: {selected_value} ({status})")

            total_processed += 1

    click.echo(f"\n{'=' * 60}")
    click.echo(f"✅ 큐레이션 완료: 총 {total_processed}개 처리")
    click.echo(f"{'=' * 60}")


@click.group()
def cli():
    """Keywords tools"""


FILE_OPTION = click.option(
    "--file", "path", type=click.Path(path_type=Path), default=Path(KEYWORDS_FILE), show_default=True,
    help="큐레이션 파일(특성 keywords_prep.json, 능력 키워드 games/<game>/data/ability_keywords.json, 후보 생성 결과 등)",
)  # fmt: skip


@cli.command()
@click.option("--lang", required=True, help="언어 코드 (예: ko)")
@click.option("--dry-run", is_flag=True, help="저장하지 않고 미리보기만")
@FILE_OPTION
@click.option("--approve-certain", "approve", is_flag=True,
              help="생성 결과가 확신(certain)인 항목을 1순위로 한꺼번에 확정한 뒤 나머지를 묻는다")  # fmt: skip
def curate(lang: str, dry_run: bool, path: Path, approve: bool):
    """키워드 큐레이션 - 번역 후보 중 하나를 선택하여 확정"""
    _curate_impl(lang, dry_run, path, approve)


@cli.command()
@click.option("--lang", required=False, help="언어 코드 (예: ko). 지정 안 하면 모두 통계.")
@FILE_OPTION
def stats(lang: str | None, path: Path):
    """현재 큐레이션 통계를 출력한다."""
    data = _load(path)
    total = 0
    curated = 0
    not_curated = 0
    legacy_strings = 0

    for item in data:
        tr = item.get("translations", {})
        if lang:
            val = tr.get(lang)
            if _is_curated(val):
                curated += 1
            elif isinstance(val, list):
                not_curated += 1
            elif isinstance(val, str):
                legacy_strings += 1
            total += 1
        else:
            for v in tr.values():
                if _is_curated(v):
                    curated += 1
                elif isinstance(v, list):
                    not_curated += 1
                elif isinstance(v, str):
                    legacy_strings += 1
                total += 1

    click.echo(f"총 항목: {len(data)}")
    if lang:
        click.echo(f"언어: {lang}")
    click.echo(f"  큐레이션 완료: {curated}")
    click.echo(f"  큐레이션 필요: {not_curated}")
    if legacy_strings > 0:
        click.echo(f"  레거시 문자열: {legacy_strings}")


if __name__ == "__main__":
    cli()

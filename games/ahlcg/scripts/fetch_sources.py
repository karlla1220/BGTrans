"""외부 원본을 `$DATA/external/`로 받는다(처음부터 DB를 만들 때 첫 단계).

    uv run python games/ahlcg/scripts/fetch_sources.py [--only arkhamdb-json-data,arkhamdb-web] [--faq-delay 0.5]

- git 저장소: ArkhamDB 카드 데이터, ArkhamCards 캠페인 데이터, 한국어판 허브(규칙서·FAQ·정오표). 있으면 `git pull`.
- 웹: arkhamdb.com `/rules` → `arkhamdb-web/rules.html`, `/faqs/<n>` → `arkhamdb-web/faqs/p<n>.html`
  (FAQ 항목이 없는 쪽이 3번 이어지면 멈춘다. 이미 받은 쪽은 건너뛴다).
- 받은 주소와 커밋·시각은 `$DATA/external/MANIFEST.json`에 적는다. 받은 원본은 고치지 않는다.
- 각 원본의 이용 조건은 docs/SOURCES.md를 본다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.rule_pairs import faq_entries_en  # noqa: E402
from src.core.games import local_data_dir  # noqa: E402

GIT_SOURCES = {
    "arkhamdb-json-data": "https://github.com/Kamalisk/arkhamdb-json-data",
    "arkham-cards-data": "https://github.com/zzorba/arkham-cards-data",
    "arkhamfiles.github.io": "https://github.com/arkhamfiles/arkhamfiles.github.io",
}
WEB = "https://arkhamdb.com"
EMPTY_FAQ_STOP = 3


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def fetch_git(name: str, url: str, ext: Path) -> dict:
    dest = ext / name
    if (dest / ".git").exists():
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-q", url, str(dest)], check=True)
    commit = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"{name}: {commit}", flush=True)
    return {"url": url, "commit": commit, "fetched_at": now()}


def fetch_web(ext: Path, delay: float) -> dict:
    dest = ext / "arkhamdb-web"
    (dest / "faqs").mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        follow_redirects=True, timeout=60, headers={"User-Agent": "BGTrans source fetcher"}
    ) as cl:
        r = cl.get(f"{WEB}/rules")
        r.raise_for_status()
        (dest / "rules.html").write_text(r.text, encoding="utf-8")
        n, empty, pages = 0, 0, 0
        while empty < EMPTY_FAQ_STOP:
            n += 1
            path = dest / "faqs" / f"p{n}.html"
            if path.exists():
                text = path.read_text(encoding="utf-8")
            else:
                r = cl.get(f"{WEB}/faqs/{n}")
                r.raise_for_status()
                text = r.text
                time.sleep(delay)
            if faq_entries_en(text):
                path.write_text(text, encoding="utf-8")
                empty, pages = 0, pages + 1
            else:
                path.unlink(missing_ok=True)
                empty += 1
    print(f"arkhamdb-web: rules.html, FAQ {pages}쪽", flush=True)
    return {
        "url": WEB,
        "pages": ["/rules", f"/faqs/1..{n - EMPTY_FAQ_STOP}"],
        "faq_pages": pages,
        "fetched_at": now(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    data = local_data_dir("ahlcg")
    ap.add_argument("--external", type=Path, default=data / "external")
    ap.add_argument("--only", default=None, help="쉼표로 구분한 원본 이름(기본 전부)")
    ap.add_argument("--faq-delay", type=float, default=0.5, help="FAQ 쪽 요청 사이 쉬는 초")
    args = ap.parse_args(argv)

    names = [*GIT_SOURCES, "arkhamdb-web"]
    only = args.only.split(",") if args.only else names
    if unknown := set(only) - set(names):
        ap.error(f"모르는 원본: {sorted(unknown)} (가능: {names})")
    args.external.mkdir(parents=True, exist_ok=True)
    manifest_path = args.external / "MANIFEST.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    for name in only:
        manifest[name] = (
            fetch_web(args.external, args.faq_delay)
            if name == "arkhamdb-web"
            else fetch_git(name, GIT_SOURCES[name], args.external)
        )
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

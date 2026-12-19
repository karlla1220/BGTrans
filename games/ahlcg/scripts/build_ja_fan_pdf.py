"""일본어 팬 번역 카드 PDF(BGG kotsume)를 ArkhamDB 카드 짝에 덧붙일 레코드로 만든다.

    uv run python games/ahlcg/scripts/build_ja_fan_pdf.py [--src DIR] [--arkhamdb DIR] [--out DIR] [--url DENSE]

- 입력: `$DATA/external/bgg_ahlcg_ja/`의 카드 PDF(`*Cards*.pdf`, ZIP 안의 것도). 캠페인 가이드·규칙서는 아직 쓰지 않는다.
- 고침: `games/ahlcg/data/ja_fan_fixes.json`(사람이 PDF와 대조해 확인한 것: PDF 자체 오류, 문단이 잘못 붙은 것).
- 읽기·잇기: `games.ahlcg.adapters.ja_fan_pdf`. 카드 면을 ArkhamDB 카드에 잇고, 이름·부제·뒷면 이름·특성은 칸으로,
  본문·플레이버는 문단을 영어 줄에 뜻 유사도(Dense 서버 `/v2/embed`)로 순서를 지켜 붙인다.
- 같은 카드·칸에 값이 여럿이면(같은 카드를 장마다 실은 PDF) 가장 많이 나온 값, 같으면 먼저 나온 값을 쓴다.

출력(<out>/, 기본 `$DATA/generated/ja_fan_pdf/`):
- overlay.jsonl: 덧씌움 레코드 `{key, field, lang, text, source, ...}`. `build_card_pairs.py --overlay`가 읽는다
- faces.jsonl: 읽은 카드 면 전체와 이어진 카드 코드(검토용)
- report.json: PDF별 면 수, 잇지 못한 면, 값이 갈린 칸, 모르는 아이콘 글자
- manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from games.ahlcg.adapters.ja_fan_pdf import (  # noqa: E402
    best_alignment,
    body_records,
    en_units,
    face_records,
    ja_units,
    match_faces,
    parse_cards,
    read_pdf,
)
from src.core.games import local_data_dir  # noqa: E402
from src.data_generation.manifest import write_manifest  # noqa: E402
from src.retrieval.dense_encoder import embed  # noqa: E402


def card_pdfs(src: Path) -> list[tuple[str, bytes]]:
    """(표시 이름, PDF 바이트). 폴더의 PDF와 ZIP 안의 PDF 중 이름에 `Cards`가 있는 것."""
    out = []
    for p in sorted(src.iterdir()):
        if p.suffix.lower() == ".pdf" and "Cards" in p.name:
            out.append((p.name, p.read_bytes()))
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith(".pdf") and "Cards" in Path(n).name:
                        out.append((f"{p.name}/{Path(n).name}", z.read(n)))
    return out


def load_cards(root: Path) -> list[dict]:
    return [
        c
        for f in sorted((root / "pack").rglob("*.json"))
        for c in json.loads(f.read_text(encoding="utf-8"))
        if c.get("name")
    ]


def encode(texts: list[str], url: str) -> dict[str, np.ndarray]:
    vec: dict[str, np.ndarray] = {}
    with httpx.Client() as cl:
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            for t, v in zip(batch, embed(cl, url, batch, "document"), strict=True):
                v = np.asarray(v, np.float32)
                vec[t] = v / np.linalg.norm(v)
    return vec


def pick(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """같은 (key, field, lang)이 여럿이면 가장 많이 나온 값, 같으면 먼저 나온 값. 갈린 칸은 따로 돌려준다."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["key"], r["field"], r["lang"]), []).append(r)
    chosen, split = [], []
    for k, rs in groups.items():
        counts = Counter(r["text"] for r in rs)
        best = max(
            counts, key=lambda t: (counts[t], -next(i for i, r in enumerate(rs) if r["text"] == t))
        )
        chosen.append(next(r for r in rs if r["text"] == best))
        if len(counts) > 1:
            split.append({"key": k[0], "field": k[1], "values": dict(counts)})
    return chosen, split


def apply_fixes(overlay: list[dict], fixes: dict) -> list[dict]:
    """`ja_fan_fixes.json`을 적용한다. fixes: 레코드 (key, field)의 `from`을 `to`로 바꾼다(사람이 확인한 것).
    drops: 레코드를 버린다(번역 파이프라인이 새로 번역한다). 맞는 레코드나 `from` 글자가 없으면 멈춘다
    (PDF·잇기가 바뀌어 고침이 낡은 것)."""
    by_key = {(r["key"], r["field"]): r for r in overlay}
    for fx in fixes["fixes"]:
        r = by_key.get((fx["key"], fx["field"]))
        if r is None or fx["from"] not in r["text"]:
            raise SystemExit(f"고침이 맞는 레코드가 없다: {fx['key']} {fx['field']} {fx['from']!r}")
        r["text"] = r["text"].replace(fx["from"], fx["to"])
        r["fixed"] = True
    dropped = {(d["key"], d["field"]) for d in fixes["drops"]}
    if stale := dropped - set(by_key):
        raise SystemExit(f"버릴 레코드가 없다: {sorted(stale)}")
    return [r for r in overlay if (r["key"], r["field"]) not in dropped]


def main(argv: list[str] | None = None) -> int:
    data = local_data_dir("ahlcg")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, default=data / "external/bgg_ahlcg_ja")
    ap.add_argument("--arkhamdb", type=Path, default=data / "external/arkhamdb-json-data")
    ap.add_argument("--out", type=Path, default=data / "generated/ja_fan_pdf")
    ap.add_argument(
        "--url", default=os.environ.get("BGTRANS_DENSE_URL", "http://localhost:8107")
    )
    ap.add_argument(
        "--threshold", type=float, default=0.3, help="문단-영어 줄 유사도 문턱(정렬 점수의 기준점)"
    )
    ap.add_argument(
        "--fixes", type=Path, default=REPO / "games/ahlcg/data/ja_fan_fixes.json",
        help="사람이 확인한 고침(PDF 자체 오류, 문단 잘못 붙음)",
    )  # fmt: skip
    args = ap.parse_args(argv)

    cards = load_cards(args.arkhamdb)
    faces_out, units, report = [], [], {"pdfs": {}, "unmatched": []}
    for name, blob in card_pdfs(args.src):
        text, info = read_pdf(Path(name), blob)
        faces = parse_cards(text)
        matched, missed = match_faces(faces, cards)
        report["pdfs"][name] = {
            **info,
            "faces": len(faces),
            "matched": len(matched),
            "unmatched": len(missed),
        }
        report["unmatched"] += [{"pdf": name, **asdict(f)} for f in missed]
        for f, c, side in matched:
            faces_out.append({"pdf": name, "code": c["code"], "side": side, **asdict(f)})
            units.append((f, c, side, en_units(c, side), ja_units(f, c)))
        print(
            f"{name}: faces {len(faces)}, matched {len(matched)}, unmatched {len(missed)}, fixed {info['fixed_mappings']}"
        )

    texts = sorted({t for *_, en, ja in units for t in [u[2] for u in en] + ja})
    print(f"encode {len(texts)} texts")
    vec = encode(texts, args.url)
    records = []
    for f, c, side, en, ja in units:
        records += face_records(f, c, side)
        if en and ja:
            sim = np.array([[vec[e[2]] @ vec[j] for j in ja] for e in en])
            en_ordered, assigned = best_alignment(en, sim, args.threshold)
            records += body_records(c, en_ordered, ja, assigned, f)
    overlay, split = pick(records)
    fixes = json.loads(args.fixes.read_text(encoding="utf-8"))
    overlay = apply_fixes(overlay, fixes)
    unknown = Counter(
        m for r in overlay for m in re.findall(r"\{(?:sym|img):\w+\}|\{sym:.\}", r["text"])
    )
    report.update({"split_values": split, "unknown_icons": dict(unknown),
                   "fields": dict(Counter(r["field"] for r in overlay)),
                   "partial": sum(bool(r.get("partial")) for r in overlay), "fixes": len(fixes["fixes"]), "drops": len(fixes["drops"])})  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "overlay.jsonl", "w", encoding="utf-8") as fh:
        for r in sorted(overlay, key=lambda r: (r["key"], r["field"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out / "faces.jsonl", "w", encoding="utf-8") as fh:
        for r in faces_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"overlay {len(overlay)} {report['fields']}, partial {report['partial']}, split {len(split)}, "
          f"unmatched faces {len(report['unmatched'])}, unknown icons {dict(unknown)}")  # fmt: skip
    write_manifest(
        args.out, script="games/ahlcg/scripts/build_ja_fan_pdf.py", args=vars(args),
        inputs=[args.src, args.arkhamdb, args.fixes],
        outputs={"overlay.jsonl": len(overlay), "faces.jsonl": len(faces_out), "unmatched": len(report["unmatched"]),
                 "model": "nemotron-embed (Nemotron-3.5-Embed-8B), input_type=document"},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

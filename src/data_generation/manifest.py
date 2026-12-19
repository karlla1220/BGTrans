"""생성물 디렉터리의 `manifest.json`: 무엇이 어떤 입력으로 언제 만들었는지(docs/DATA.md)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HASH_LIMIT = 300 * 1024 * 1024  # 이보다 큰 파일은 해시 대신 크기만 적는다


def _git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def repo_state() -> dict[str, Any]:
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))}


def describe_input(path: Path) -> dict[str, Any]:
    """파일은 sha256(큰 파일은 크기), git 저장소 디렉터리는 원격 주소와 커밋."""
    path = path.resolve()
    if path.is_dir():
        if (path / ".git").exists():
            return {"path": str(path), "git_url": _git("remote", "get-url", "origin", cwd=path),
                    "git_commit": _git("rev-parse", "HEAD", cwd=path)}  # fmt: skip
        return {"path": str(path), "dir": True}
    if not path.exists():  # 선택 입력(지난 실행의 캐시, 평가 사본)이 없을 때
        return {"path": str(path), "missing": True}
    size = path.stat().st_size
    out: dict[str, Any] = {"path": str(path), "bytes": size}
    if size <= HASH_LIMIT:
        out["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def write_manifest(out_dir: Path, *, script: str, args: Mapping[str, Any], inputs: Sequence[Path],
                   outputs: Mapping[str, Any]) -> Path:  # fmt: skip
    data = {
        "script": script,
        "repo": repo_state(),
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "args": {k: str(v) for k, v in args.items()},
        "inputs": [describe_input(p) for p in inputs],
        "outputs": dict(outputs),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path

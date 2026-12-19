"""공용 LanceDB 열기.

공용 테이블을 쓰는 것은 `scripts/build_lancedb.py` 하나다. 워크트리와 실험은 읽기만 한다.
경로는 모든 워크트리가 같은 절대경로를 쓰도록 `BGTRANS_LANCEDB_URI`,
`$BGTRANS_DATA_DIR/<게임>/lancedb`(`src.core.games.local_data_dir`) 순서로 정한다.
"""

from __future__ import annotations

import os
from pathlib import Path

import lancedb

from src.core.games import DEFAULT_GAME, local_data_dir


def default_store_uri(lang: str = "ko", game: str = DEFAULT_GAME) -> str:
    """환경 변수로 공용 DB 경로를 정한다. `config/rag/default.yaml`의 `store.uri`와 같은 규칙(대상 언어마다 `lancedb/<lang>`)."""
    explicit = os.environ.get("BGTRANS_LANCEDB_URI")
    if explicit:
        return explicit
    return str(local_data_dir(game) / "lancedb" / lang)


def open_store(uri: str | None = None, *, create: bool = False) -> lancedb.DBConnection:
    """로컬 LanceDB를 연다. 디렉터리가 없으면 `create=True`가 아닌 한 오류로 올린다."""
    path = Path(uri if uri is not None else default_store_uri()).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if not path.is_dir():
        if not create:
            raise FileNotFoundError(
                f"LanceDB 디렉터리가 없다: {path} (scripts/build_lancedb.py로 먼저 적재한다)"
            )
        path.mkdir(parents=True)
    return lancedb.connect(str(path))

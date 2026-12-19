"""게임 팩 위치. 게임마다 `games/<game_id>/`에 프로필, 게임 전용 지침, 사람이 정한 데이터(`data/`)를 두고,
받은 원본·만든 것·검색 DB는 저장소 밖 `$BGTRANS_DATA_DIR/<game_id>/`에 둔다(`local_data_dir`)."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GAMES_DIR = REPO / "games"
DEFAULT_GAME = os.environ.get("BGTRANS_GAME") or "ahlcg"  # config.yaml `game`과 같은 규칙


def game_dir(game_id: str = DEFAULT_GAME) -> Path:
    """게임 팩 폴더(`games/<game_id>`)."""
    return GAMES_DIR / game_id


def game_data_dir(game_id: str = DEFAULT_GAME) -> Path:
    """게임 팩의 사람이 정한 데이터(용어집, 큐레이션, 문형, 공식 번역 짝)."""
    return game_dir(game_id) / "data"


def local_data_dir(game_id: str = DEFAULT_GAME) -> Path:
    """게임별 로컬 데이터(`external/`, `generated/`, `lancedb/`): `$BGTRANS_DATA_DIR/<game_id>`.

    `BGTRANS_DATA_DIR` 기본은 `~/.local/share/bgtrans`. `config/paths/default.yaml`·`config/rag/default.yaml`과 같은 규칙.
    """
    root = os.environ.get("BGTRANS_DATA_DIR") or str(Path.home() / ".local/share/bgtrans")
    return Path(root) / game_id

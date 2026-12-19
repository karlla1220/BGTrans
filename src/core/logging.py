from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from ..config.settings import get_settings

_LOGGER_CACHE: dict[str, logging.Logger] = {}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat().replace("+00:00", "Z"),
            "lvl": record.levelname.lower(),
            "name": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # Merge extra dict if present
        for k, v in getattr(record, "__dict__", {}).items():
            if k.startswith("_logextra_"):
                payload[k.removeprefix("_logextra_")] = v
        return json.dumps(payload, ensure_ascii=False)


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        base = [
            f"ts={datetime.fromtimestamp(record.created, UTC).isoformat().replace('+00:00','Z')}",
            f"lvl={record.levelname.lower()}",
            f"name={record.name}",
            f"msg={record.getMessage().replace(' ', '_')}",
        ]
        for k, v in getattr(record, "__dict__", {}).items():
            if k.startswith("_logextra_"):
                base.append(f"{k.removeprefix('_logextra_')}={v}")
        if record.exc_info:
            base.append("exc=1")
        return " ".join(base)


def _build_logger(name: str, to_stdout: bool = True) -> logging.Logger:
    settings = get_settings()
    log_dir: Path = settings.paths.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:  # already configured
        return logger
    class TqdmStreamHandler(logging.Handler):
        """Logging handler that uses tqdm.write to avoid breaking progress bars."""
        def emit(self, record: logging.LogRecord) -> None:  # type: ignore[override]
            msg = self.format(record)
            tqdm.write(msg)

    if settings.logging.format == "json":
        formatter = JsonFormatter()
    else:
        formatter = KeyValueFormatter()

    if to_stdout:
        handler = TqdmStreamHandler()
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    fh = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    level = getattr(logging, settings.logging.level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_logger(name: str, to_stdout: bool = True) -> logging.Logger:
    if name not in _LOGGER_CACHE:
        _LOGGER_CACHE[name] = _build_logger(name, to_stdout=to_stdout)
    return _LOGGER_CACHE[name]


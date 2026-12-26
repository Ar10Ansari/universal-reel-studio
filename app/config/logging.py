"""Structured JSONL logging with secret redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z\.\-_]{16,}"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?[^\s'\"]{8,}"),
]


def redact_secrets(text: str) -> str:
    """Mask known API key or bearer token shapes before logging."""
    masked = text
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[REDACTED_SECRET]", masked)
    return masked


class JsonLineFormatter(logging.Formatter):
    """Emit one JSON object per log record for reliable audit logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure workspace JSONL and console logging."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("reel_studio")
    logger.setLevel(level)
    if logger.handlers:
        return logger

    file_handler = logging.FileHandler(logs_dir / "reel_studio.jsonl", encoding="utf-8")
    file_handler.setFormatter(JsonLineFormatter())
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    console_handler.setLevel(level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

"""Append-only JSONL query log. Logging must never break a query."""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

DEFAULT_PATH = os.environ.get("QUERY_LOG_PATH", "logs/queries.jsonl")
MAX_QUESTION_CHARS = 200


def log_query(record: dict, path: str | None = None) -> bool:
    """Write one JSON line. Returns True on success, False if writing failed.

    Adds `ts` and `id` if missing and truncates `question`. Never pass API keys or
    full document text in `record`.
    """
    try:
        rec = dict(record)
        rec.setdefault("ts", datetime.now(timezone.utc).isoformat())
        rec.setdefault("id", str(uuid.uuid4()))
        if isinstance(rec.get("question"), str):
            rec["question"] = rec["question"][:MAX_QUESTION_CHARS]
        target = path or DEFAULT_PATH
        folder = os.path.dirname(target)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return True
    except Exception as exc:  # noqa: BLE001 - logging must not break the app
        logger.warning("Could not write query log: %s", exc)
        return False

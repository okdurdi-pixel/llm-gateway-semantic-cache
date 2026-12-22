"""Structured (JSON-lines) request logging.

One JSON object per gateway request, suitable for log aggregation
(Loki/Elastic/CloudWatch) without a parsing regex. Prompts and responses
are **never** logged — only a short SHA-256 fingerprint of the prompt,
so a log line can be correlated with a client report without leaking
user content into the log pipeline. Tenant ids are logged because cost
attribution is the point; treat the log stream as internal.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time


def prompt_fingerprint(prompt: str) -> str:
    """Stable, non-reversible 12-hex-char id for a prompt."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


class JsonLogFormatter(logging.Formatter):
    """Render log records carrying ``event_fields`` as one JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "event_fields", {}))
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, sort_keys=True, default=str)


def get_logger(name: str = "llm_gateway") -> logging.Logger:
    """Logger preconfigured with the JSON formatter (idempotent)."""
    logger = logging.getLogger(name)
    if not any(isinstance(h.formatter, JsonLogFormatter)
               for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_request(logger: logging.Logger, *, outcome: str, tenant: str,
                model: str, strategy: str, prompt: str, cached: bool,
                cost_usd: float, avoided_cost_usd: float,
                prompt_tokens: int, completion_tokens: int,
                latency_ms: float, attempts: int) -> None:
    """Emit the canonical per-request event. No prompt/response text."""
    logger.info("gateway_request", extra={"event_fields": {
        "outcome": outcome,
        "tenant": tenant,
        "model": model,
        "strategy": strategy,
        "prompt_sha256_12": prompt_fingerprint(prompt),
        "cached": cached,
        "cost_usd": round(cost_usd, 8),
        "avoided_cost_usd": round(avoided_cost_usd, 8),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": round(latency_ms, 2),
        "attempts": attempts,
        "logged_at": round(time.time(), 3),
    }})

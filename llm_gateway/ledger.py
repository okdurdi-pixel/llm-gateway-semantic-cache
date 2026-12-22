"""Durable usage ledger backed by SQLite (stdlib ``sqlite3``).

The in-memory :class:`~llm_gateway.accounting.Accountant` answers "what
has this process spent?"; this ledger answers "what did tenant X spend
last week?" across restarts. Every gateway request (cache hit or model
call) appends one row. Amounts are stored as integer micro-USD to avoid
float drift in aggregation; the public API speaks USD floats.

This is deliberately the smallest durable store that is honest: a single
SQLite file with WAL journalling. In production the same schema moves to
Postgres unchanged (see docs/ARCHITECTURE.md); the gateway only depends
on :meth:`SqliteLedger.record` and the query methods below.
"""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_events (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                REAL    NOT NULL,
    tenant            TEXT    NOT NULL,
    model             TEXT    NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_micro_usd    INTEGER NOT NULL,
    avoided_micro_usd INTEGER NOT NULL DEFAULT 0,
    cached            INTEGER NOT NULL DEFAULT 0,
    strategy          TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_usage_tenant_ts ON usage_events(tenant, ts);
CREATE INDEX IF NOT EXISTS idx_usage_model_ts  ON usage_events(model, ts);
"""


def _to_micro(usd: float) -> int:
    return int(round(usd * 1_000_000))


@dataclass(frozen=True)
class LedgerTotals:
    requests: int
    cache_hits: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    avoided_cost_usd: float

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.requests if self.requests else 0.0


class SqliteLedger:
    """Append-only usage ledger. Thread-safe; one connection, WAL mode."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # -- writes ---------------------------------------------------------
    def record(self, *, tenant: str, model: str, prompt_tokens: int,
               completion_tokens: int, cost_usd: float,
               avoided_cost_usd: float = 0.0, cached: bool = False,
               strategy: str = "", ts: float | None = None) -> int:
        """Append one usage row; returns its row id."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO usage_events (ts, tenant, model, prompt_tokens,"
                " completion_tokens, cost_micro_usd, avoided_micro_usd,"
                " cached, strategy) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time() if ts is None else ts, tenant, model,
                 prompt_tokens, completion_tokens, _to_micro(cost_usd),
                 _to_micro(avoided_cost_usd), int(cached), strategy))
            self._conn.commit()
            return int(cur.lastrowid)

    # -- reads ----------------------------------------------------------
    def _totals(self, where: str, params: tuple) -> LedgerTotals:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(cached),0) AS hits,"
            " COALESCE(SUM(prompt_tokens),0) AS pt,"
            " COALESCE(SUM(completion_tokens),0) AS ct,"
            " COALESCE(SUM(cost_micro_usd),0) AS cost,"
            " COALESCE(SUM(avoided_micro_usd),0) AS avoided"
            f" FROM usage_events {where}", params).fetchone()
        return LedgerTotals(
            requests=row["n"], cache_hits=row["hits"],
            prompt_tokens=row["pt"], completion_tokens=row["ct"],
            cost_usd=row["cost"] / 1_000_000,
            avoided_cost_usd=row["avoided"] / 1_000_000)

    def totals(self, *, tenant: str | None = None, model: str | None = None,
               since: float | None = None,
               until: float | None = None) -> LedgerTotals:
        clauses, params = [], []
        for column, value in (("tenant", tenant), ("model", model)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            clauses.append("ts >= ?")
            params.append(since)
        if until is not None:
            clauses.append("ts < ?")
            params.append(until)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            return self._totals(where, tuple(params))

    def by_tenant(self, *, since: float | None = None) -> dict[str, LedgerTotals]:
        with self._lock:
            tenants = [r[0] for r in self._conn.execute(
                "SELECT DISTINCT tenant FROM usage_events ORDER BY tenant")]
        return {t: self.totals(tenant=t, since=since) for t in tenants}

    def daily_cost(self, *, tenant: str | None = None) -> list[dict]:
        """Cost per UTC day — the shape a billing dashboard consumes."""
        where, params = "", ()
        if tenant is not None:
            where, params = "WHERE tenant = ?", (tenant,)
        with self._lock:
            rows = self._conn.execute(
                "SELECT date(ts, 'unixepoch') AS day, COUNT(*) AS n,"
                " SUM(cost_micro_usd) AS cost, SUM(avoided_micro_usd) AS avoided"
                f" FROM usage_events {where} GROUP BY day ORDER BY day",
                params).fetchall()
        return [{"day": r["day"], "requests": r["n"],
                 "cost_usd": r["cost"] / 1_000_000,
                 "avoided_cost_usd": r["avoided"] / 1_000_000} for r in rows]

    def export_csv(self) -> str:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, tenant, model, prompt_tokens, completion_tokens,"
                " cost_micro_usd, avoided_micro_usd, cached, strategy"
                " FROM usage_events ORDER BY id").fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ts", "tenant", "model", "prompt_tokens",
                         "completion_tokens", "cost_usd",
                         "avoided_cost_usd", "cached", "strategy"])
        for r in rows:
            writer.writerow([r["ts"], r["tenant"], r["model"],
                             r["prompt_tokens"], r["completion_tokens"],
                             r["cost_micro_usd"] / 1_000_000,
                             r["avoided_micro_usd"] / 1_000_000,
                             bool(r["cached"]), r["strategy"]])
        return buf.getvalue()

    def count(self) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM usage_events").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

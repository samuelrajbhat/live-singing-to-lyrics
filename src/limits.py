"""Durable local accounting. Reserve before every HTTP attempt, including retries."""

import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .io_utils import utc
from .remote import RemoteError


class Limits:
    def __init__(self, limit=550, budget=3.0, path=Path(".cache/umn-ledger.sqlite3")):
        if limit < 0 or not math.isfinite(budget) or budget < 0:
            raise ValueError("Limits must be finite and nonnegative")
        self.limit = limit
        self.budget = budget
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, at TEXT, model TEXT, route TEXT,
                reserved REAL, charged REAL, status TEXT, elapsed REAL)""")

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=15)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def reserve(self, model, route, amount):
        if not math.isfinite(amount) or amount < 0:
            raise RemoteError("Invalid reservation")
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            n, total = conn.execute(
                "SELECT COUNT(*),COALESCE(SUM(COALESCE(charged,reserved)),0) FROM attempts"
            ).fetchone()
            if n >= self.limit or total + amount > self.budget + 1e-12:
                raise RemoteError(
                    "Gateway request or spend limit reached",
                    {"attempts": 0, "limit": True},
                )
            return conn.execute(
                "INSERT INTO attempts(at,model,route,reserved) VALUES(?,?,?,?)",
                (utc(), model, route, amount),
            ).lastrowid

    def finish(self, idx, status, elapsed, cost):
        with self.connection() as conn:
            conn.execute(
                "UPDATE attempts SET status=?, elapsed=?, charged=? WHERE id=?",
                (status, elapsed, cost, idx),
            )

    def summary(self):
        with self.connection() as conn:
            n, charged, reserved = conn.execute(
                "SELECT COUNT(*),COALESCE(SUM(charged),0),COALESCE(SUM(CASE WHEN charged IS NULL THEN reserved ELSE 0 END),0) FROM attempts"
            ).fetchone()
        return dict(
            attempts=n,
            estimated_usd=charged,
            unpriced_reserves_usd=reserved,
            request_limit=self.limit,
            budget_usd=self.budget,
        )

    def export(self, folder):
        """Keep the usage history portable without keys, prompts or provider error bodies."""
        from .io_utils import write_csv, write_json

        folder.mkdir(exist_ok=False, parents=True)
        with self.connection() as conn:
            conn.row_factory = sqlite3.Row
            attempts = [
                dict(row)
                for row in conn.execute(
                    "SELECT id,at,model,route,reserved AS reserve_usd, charged AS estimated_usd,status,elapsed AS request_ms FROM attempts ORDER BY id"
                )
            ]
        if attempts:
            write_csv(folder / "attempts.csv", attempts)
        write_json(folder / "limits.json", self.summary())

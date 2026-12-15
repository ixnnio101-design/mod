from __future__ import annotations

import sqlite3
import math
import threading
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "telemetry.sqlite3"


class Telemetry:
    """Stores operational metadata only; never persists prompts or generated text."""

    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS chat_events (
                    id INTEGER PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    success INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    backend TEXT,
                    retrieved INTEGER NOT NULL,
                    input_chars INTEGER NOT NULL,
                    output_chars INTEGER NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_chat_events_created ON chat_events(created_at)")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def record(self, *, request_id: str, success: bool, latency_ms: float,
               backend: str | None, retrieved: int, input_chars: int, output_chars: int) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO chat_events
                   (request_id, success, latency_ms, backend, retrieved, input_chars, output_chars)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (request_id, int(success), max(0.0, float(latency_ms)), backend,
                 max(0, int(retrieved)), max(0, int(input_chars)), max(0, int(output_chars))),
            )
            db.execute("""
                DELETE FROM chat_events WHERE id NOT IN
                (SELECT id FROM chat_events ORDER BY id DESC LIMIT 5000)
            """)

    def summary(self) -> dict:
        with self._lock, self._connect() as db:
            totals = db.execute("""
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(success), 0) AS successful,
                       COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                       COALESCE(AVG(retrieved), 0) AS avg_retrieved,
                       COALESCE(SUM(input_chars), 0) AS input_chars,
                       COALESCE(SUM(output_chars), 0) AS output_chars
                FROM chat_events
            """).fetchone()
            latencies = [float(row[0]) for row in db.execute(
                "SELECT latency_ms FROM chat_events ORDER BY latency_ms"
            ).fetchall()]
        count = int(totals["requests"])
        p95 = latencies[min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)] if latencies else 0.0
        return {
            "requests": count,
            "successful": int(totals["successful"]),
            "failed": count - int(totals["successful"]),
            "success_rate": round(int(totals["successful"]) / count, 4) if count else None,
            "avg_latency_ms": round(float(totals["avg_latency_ms"]), 2),
            "p50_latency_ms": round(median(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": round(p95, 2),
            "avg_retrieved_chunks": round(float(totals["avg_retrieved"]), 2),
            "input_chars_total": int(totals["input_chars"]),
            "output_chars_total": int(totals["output_chars"]),
            "retained_events": count,
            "privacy": "Prompts and generated text are not stored.",
        }


telemetry = Telemetry()

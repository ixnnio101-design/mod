from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "tool_cache.sqlite3"


class ToolCache:
    def __init__(self, path: Path = DB_PATH, ttl_seconds: int = 900):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(30, min(int(ttl_seconds), 86400))
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS cache(
                cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, expires_at REAL NOT NULL
            )""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=20)

    @staticmethod
    def key(tool: str, arguments: dict) -> str:
        raw = json.dumps({"tool": tool, "arguments": arguments}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, tool: str, arguments: dict):
        key = self.key(tool, arguments)
        with self._connect() as db:
            row = db.execute("SELECT payload,expires_at FROM cache WHERE cache_key=?", (key,)).fetchone()
            if not row:
                return None
            if row[1] < time.time():
                db.execute("DELETE FROM cache WHERE cache_key=?", (key,))
                return None
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return None

    def set(self, tool: str, arguments: dict, payload: dict) -> None:
        key = self.key(tool, arguments)
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO cache(cache_key,payload,expires_at) VALUES(?,?,?)",
                       (key, encoded, time.time() + self.ttl_seconds))
            db.execute("DELETE FROM cache WHERE expires_at < ?", (time.time(),))

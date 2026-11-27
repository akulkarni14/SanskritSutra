"""Small local SQLite store for temporary documents and learning progress."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

from .config import STORAGE


class LocalStore:
    def __init__(self):
        STORAGE.mkdir(parents=True, exist_ok=True)
        self.path = STORAGE / "sanskritsutra.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, payload TEXT NOT NULL, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS progress (passage_id TEXT PRIMARY KEY, read_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts (challenge_id TEXT PRIMARY KEY, correct INTEGER NOT NULL, completed_at TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete = ON")
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def save_document(self, pages: list[dict]) -> str:
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO documents VALUES (?, ?, ?)", (identifier, json.dumps(pages), datetime.now(timezone.utc).isoformat()))
        return identifier

    def get_document(self, identifier: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload, created FROM documents WHERE id = ?", (identifier,)).fetchone()
        return None if not row else {"document_id": identifier, "pages": json.loads(row["payload"]), "created": row["created"]}

    def list_documents(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT id, payload, created FROM documents ORDER BY created DESC").fetchall()
        return [{"document_id": row["id"], "pages": len(json.loads(row["payload"])), "created": row["created"]} for row in rows]

    def delete_document(self, identifier: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM documents WHERE id = ?", (identifier,)).rowcount > 0

    def mark_read(self, passage_id: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO progress VALUES (?, ?)", (passage_id, datetime.now(timezone.utc).isoformat()))

    def progress(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT passage_id, read_at FROM progress ORDER BY read_at DESC").fetchall()]

    def reset_progress(self) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM progress")

    def record_attempt(self, challenge_id: str, correct: bool) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO attempts VALUES (?, ?, ?)", (challenge_id, int(correct), datetime.now(timezone.utc).isoformat()))

    def attempts(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT challenge_id, correct, completed_at FROM attempts ORDER BY completed_at DESC").fetchall()]

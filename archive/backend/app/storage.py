import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4
from .config import STORAGE


class Store:
    def __init__(self, directory=STORAGE):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "local.sqlite3"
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

    def save_document(self, pages):
        did = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO documents VALUES (?, ?, ?)", (did, json.dumps(pages), datetime.now(timezone.utc).isoformat()))
        return did

    def has_document(self, did):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM documents WHERE id = ?", (did,)).fetchone() is not None

    def delete_document(self, did):
        with self.connect() as db:
            return db.execute("DELETE FROM documents WHERE id = ?", (did,)).rowcount > 0

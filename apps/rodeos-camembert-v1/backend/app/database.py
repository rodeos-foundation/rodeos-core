import json
import sqlite3
from datetime import datetime, timezone
from .config import settings

DB_PATH = settings.data_dir / "rodeos.sqlite3"


def connect():
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def initialize():
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, category TEXT NOT NULL,
            biological_space TEXT NOT NULL, description TEXT NOT NULL, payload TEXT NOT NULL,
            created_at TEXT NOT NULL)""")


def create_record(item):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as db:
        cur = db.execute("INSERT INTO records(name,category,biological_space,description,payload,created_at) VALUES(?,?,?,?,?,?)",
            (item.name, item.category, item.biological_space, item.description, json.dumps(item.payload), now))
        row = db.execute("SELECT * FROM records WHERE id=?", (cur.lastrowid,)).fetchone()
    return row_to_dict(row)


def list_records(category=None, limit=100):
    with connect() as db:
        if category:
            rows = db.execute("SELECT * FROM records WHERE category=? ORDER BY id DESC LIMIT ?", (category, limit)).fetchall()
        else:
            rows = db.execute("SELECT * FROM records ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [row_to_dict(r) for r in rows]


def row_to_dict(r):
    return {"id": r["id"], "name": r["name"], "category": r["category"],
            "biological_space": r["biological_space"], "description": r["description"],
            "payload": json.loads(r["payload"]), "created_at": r["created_at"]}

"""Permanent session history, stored in history.db next to this file."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB = Path(__file__).with_name("history.db")
FIELDS = ("title", "transcript", "summary", "action_items", "key_decisions", "open_questions")


def _run(sql: str, params=()):
    with closing(sqlite3.connect(DB, timeout=10)) as con, con:
        con.row_factory = sqlite3.Row
        con.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, language TEXT, source TEXT,
            title TEXT, transcript TEXT, summary TEXT, action_items TEXT,
            key_decisions TEXT, open_questions TEXT, chat TEXT DEFAULT '[]')""")
        cur = con.execute(sql, params)
        return cur.fetchall(), cur.lastrowid


def save_session(result: dict, language: str, source: str) -> int:
    cols = ("created", "language", "source", *FIELDS)
    values = (datetime.now().isoformat(timespec="seconds"), language, source,
              *(str(result[f]) for f in FIELDS))
    marks = ",".join("?" * len(cols))
    return _run(f"INSERT INTO sessions ({','.join(cols)}) VALUES ({marks})", values)[1]


def list_sessions() -> list:
    return _run("SELECT id, created, language, title, transcript, summary FROM sessions ORDER BY id DESC")[0]


def load_session(session_id: int):
    """Return (result, chat_history), or None if the session no longer exists."""
    rows = _run("SELECT * FROM sessions WHERE id=?", (session_id,))[0]
    if not rows:
        return None
    result = {f: rows[0][f] for f in FIELDS}
    result["rag_chain"] = None  # rebuilt from the transcript on the first question
    return result, json.loads(rows[0]["chat"])


def save_chat(session_id, chat: list):
    if session_id:
        _run("UPDATE sessions SET chat=? WHERE id=?", (json.dumps(chat), session_id))


def delete_session(session_id: int):
    _run("DELETE FROM sessions WHERE id=?", (session_id,))
#!/usr/bin/env python3
"""
database.py

SQLite-backed chat storage: multiple separate chats, each with its own
message history -- replaces the old single flat .java_ai/chat_history.json
approach with proper ChatGPT-style multi-chat storage.
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path.cwd() / ".java_ai" / "chats.db"


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (chat_id) REFERENCES chats (id)
        )
    """)
    conn.commit()
    conn.close()


def _now():
    return datetime.now(timezone.utc).isoformat()


def create_chat(title="New Chat"):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "INSERT INTO chats (title, created_at) VALUES (?, ?)",
        (title, _now())
    )
    chat_id = cur.lastrowid
    conn.commit()
    conn.close()
    return chat_id


def rename_chat(chat_id, new_title):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE chats SET title = ? WHERE id = ?", (new_title, chat_id))
    conn.commit()
    conn.close()


def save_message(chat_id, role, content):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO messages (chat_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (chat_id, role, content, _now())
    )
    conn.commit()
    conn.close()


def get_chat_history(chat_id):
    """Returns messages formatted as [{"role": "user", "content": "..."}] --
    the exact shape java_ai_engine.py's generate_and_heal() already expects."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id ASC",
        (chat_id,)
    ).fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


def list_chats():
    """Returns all chats, most recently created first, for the sidebar."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, title, created_at FROM chats ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "created_at": r[2]} for r in rows]


def delete_chat(chat_id):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
    conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    conn.commit()
    conn.close()

"""History storage — SQLite, standard library only.

Every generation is saved with the MIDI bytes and the settings that produced it,
so a user can come back to something they liked instead of trying to re-roll it.
(Sampling is stochastic; without history, a good result you did not download is
simply gone. That is the actual reason this feature matters.)

Where the database lives
------------------------
`LMM_DB` (default `data/history.db`).

⚠️ On a free Hugging Face Space the container filesystem is **ephemeral** — it
resets on every restart and rebuild. Three options, in increasing durability:

  1. Do nothing. History works within a session and is lost on restart. Fine for
     a workshop, fine for a demo.
  2. Enable persistent storage on the Space (a paid add-on) and set
     `LMM_DB=/data/history.db`.
  3. Back it with a private HF Dataset repo — more moving parts, free, and the
     right answer if you want history that genuinely lasts.

Say which one you chose in your write-up. "I knew the disk was ephemeral and
accepted it" reads very differently from not having thought about it.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

def _default_db_path() -> Path:
    """Pick a database location that is actually writable.

    Cloud Run (and any read-only container) will not let us create
    `data/history.db` next to the code. Without this the startup event raises,
    uvicorn never binds the port, and the platform reports only "the container
    failed to start and listen on PORT" — which points at networking and sends
    you looking in completely the wrong place.
    """
    explicit = os.environ.get("LMM_DB")
    if explicit:
        return Path(explicit)

    candidate = Path("data/history.db")
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        probe = candidate.parent / ".write_test"
        probe.touch()
        probe.unlink()
        return candidate
    except OSError:
        # Read-only app directory: use the writable scratch space instead.
        # History then lives only as long as the instance, which is already
        # true on any scale-to-zero platform.
        return Path("/tmp/lmm/history.db")


DB_PATH = _default_db_path()

# Generous, but stops one runaway user filling the disk.
MAX_ITEMS_PER_USER = int(os.environ.get("LMM_MAX_HISTORY", "200"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    user_name   TEXT,
    created_at  REAL NOT NULL,
    mode        TEXT NOT NULL,
    title       TEXT,
    tags        TEXT NOT NULL DEFAULT '{}',
    params      TEXT NOT NULL DEFAULT '{}',
    n_notes     INTEGER DEFAULT 0,
    midi        BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_time
    ON generations (user_id, created_at DESC);

-- User-trained styles. `vectors` is the raw float32 soft prefix from
-- lmm/style.py — about 2 KB, which is why it lives in a column rather than a
-- file store. `status` drives the UI while a background job runs.
CREATE TABLE IF NOT EXISTS styles (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    name        TEXT NOT NULL,
    slug        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    method      TEXT NOT NULL DEFAULT 'embedding',
    status      TEXT NOT NULL DEFAULT 'queued',   -- queued|training|ready|failed
    progress    REAL DEFAULT 0.0,
    message     TEXT,
    n_files     INTEGER DEFAULT 0,
    steps       INTEGER DEFAULT 0,
    final_loss  REAL,
    improvement REAL,
    d_model     INTEGER,
    vectors     BLOB
);
CREATE INDEX IF NOT EXISTS idx_style_user ON styles (user_id, created_at DESC);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False because FastAPI runs sync endpoints in a
    # threadpool; each call opens and closes its own connection anyway.
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init() -> None:
    with _connect() as con:
        con.executescript(_SCHEMA)


def save(
    user_id: str,
    user_name: str | None,
    mode: str,
    midi: bytes,
    tags: dict,
    params: dict,
    n_notes: int = 0,
    title: str | None = None,
) -> str:
    gid = uuid.uuid4().hex[:12]
    with _connect() as con:
        con.execute(
            "INSERT INTO generations "
            "(id,user_id,user_name,created_at,mode,title,tags,params,n_notes,midi) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (gid, user_id, user_name, time.time(), mode, title,
             json.dumps(tags), json.dumps(params), n_notes, midi),
        )
        # Trim oldest beyond the cap.
        con.execute(
            "DELETE FROM generations WHERE id IN ("
            "  SELECT id FROM generations WHERE user_id=? "
            "  ORDER BY created_at DESC LIMIT -1 OFFSET ?)",
            (user_id, MAX_ITEMS_PER_USER),
        )
    return gid


def list_for(user_id: str, limit: int = 100) -> list[dict]:
    """Metadata only — never the blobs. Returning 100 MIDI files as base64 in
    one JSON payload would make the history page crawl."""
    with _connect() as con:
        rows = con.execute(
            "SELECT id,created_at,mode,title,tags,params,n_notes "
            "FROM generations WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "mode": r["mode"],
            "title": r["title"],
            "tags": json.loads(r["tags"]),
            "params": json.loads(r["params"]),
            "n_notes": r["n_notes"],
        }
        for r in rows
    ]


def get_midi(user_id: str, gid: str) -> bytes | None:
    with _connect() as con:
        row = con.execute(
            "SELECT midi FROM generations WHERE id=? AND user_id=?", (gid, user_id)
        ).fetchone()
    return row["midi"] if row else None


def rename(user_id: str, gid: str, title: str) -> bool:
    with _connect() as con:
        cur = con.execute(
            "UPDATE generations SET title=? WHERE id=? AND user_id=?",
            (title[:120], gid, user_id),
        )
    return cur.rowcount > 0


def delete(user_id: str, gid: str) -> bool:
    with _connect() as con:
        cur = con.execute(
            "DELETE FROM generations WHERE id=? AND user_id=?", (gid, user_id)
        )
    return cur.rowcount > 0


def adopt(anon_id: str, user_id: str, user_name: str | None) -> int:
    """Move an anonymous session's history onto a real account at sign-in.

    Without this, someone generates five things, then logs in, and watches all
    five vanish. Small function, disproportionately important to how the app
    feels.
    """
    if anon_id == user_id:
        return 0
    with _connect() as con:
        cur = con.execute(
            "UPDATE generations SET user_id=?, user_name=? WHERE user_id=?",
            (user_id, user_name, anon_id),
        )
    return cur.rowcount


# --------------------------------------------------------------------------
# styles
# --------------------------------------------------------------------------


def _slugify(name: str) -> str:
    import re
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:40] or "style"


def create_style(user_id: str, name: str, method: str = "embedding") -> tuple[str, str]:
    """Reserve a style row before training starts, so the UI can show progress."""
    sid = uuid.uuid4().hex[:12]
    slug = _slugify(name)
    with _connect() as con:
        # Slugs must be unique per user — they become chip labels and generation
        # parameters, and two identical chips is a confusing UI.
        existing = {r["slug"] for r in con.execute(
            "SELECT slug FROM styles WHERE user_id=?", (user_id,))}
        base, n = slug, 2
        while slug in existing:
            slug = f"{base}_{n}"
            n += 1
        con.execute(
            "INSERT INTO styles (id,user_id,name,slug,created_at,method,status) "
            "VALUES (?,?,?,?,?,?, 'queued')",
            (sid, user_id, name[:60], slug, time.time(), method),
        )
    return sid, slug


def update_style(sid: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    with _connect() as con:
        con.execute(f"UPDATE styles SET {cols} WHERE id=?",
                    (*fields.values(), sid))


def list_styles(user_id: str) -> list[dict]:
    """Metadata only — the vectors are needed by the model, not the browser."""
    with _connect() as con:
        rows = con.execute(
            "SELECT id,name,slug,created_at,method,status,progress,message,"
            "n_files,steps,final_loss,improvement FROM styles "
            "WHERE user_id=? ORDER BY created_at DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_style_vectors(user_id: str, slug: str) -> tuple[bytes, int] | None:
    with _connect() as con:
        row = con.execute(
            "SELECT vectors,d_model FROM styles "
            "WHERE user_id=? AND slug=? AND status='ready'", (user_id, slug)).fetchone()
    if not row or row["vectors"] is None:
        return None
    return row["vectors"], row["d_model"]


def delete_style(user_id: str, sid: str) -> bool:
    with _connect() as con:
        cur = con.execute("DELETE FROM styles WHERE id=? AND user_id=?", (sid, user_id))
    return cur.rowcount > 0


def adopt_styles(anon_id: str, user_id: str) -> int:
    if anon_id == user_id:
        return 0
    with _connect() as con:
        cur = con.execute("UPDATE styles SET user_id=? WHERE user_id=?",
                          (user_id, anon_id))
    return cur.rowcount

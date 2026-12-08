"""Public lobby chat storage for Terry's Room (the cross-room plaza).

The lobby is a shared plaza where people who have a room of their own
can talk to each other in real time. Participants introduce themselves
with their room name and their Instagram handle; the handle is shown
as a link to their Instagram profile, so Instagram is the identity
and the entry point while the chat itself rides this server. Unlike
the per-room chat there is no AI host here — this is a place for
humans to talk to each other.

Terry himself can also join: a post carrying the server API key is
stored as an owner entry (``owner: true``, name forced to Terry's).
Clearing the log requires the server API key (enforced by
:class:`AuthMiddleware` — only the exact collection path is exempted
there, never ``/v1/lobby/clear``).

Entries live in memory and are mirrored to ``lobby.json`` under the
OpenJarvis data dir on every change. Persistence is best-effort: on
hosts with an ephemeral filesystem (e.g. Render's free plan) the file
vanishes on restart and the log simply starts empty again.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone

from openjarvis.core.paths import get_data_dir
from openjarvis.server.guestbook import strip_html
from openjarvis.server.roomchat import TERRY_NAME

logger = logging.getLogger(__name__)

MAX_IG_LENGTH = 30
MAX_ENTRIES = 500
RATE_LIMIT_SECONDS = 60.0

_IG_INVALID_RE = re.compile(r"[^A-Za-z0-9._]")

_lock = threading.Lock()
_entries: list[dict] | None = None
_last_post_at: dict[str, float] = {}


def sanitize_ig(value: str) -> str:
    """Reduce *value* to a bare Instagram handle.

    A leading ``@`` is dropped and every character outside
    ``[A-Za-z0-9._]`` (the characters Instagram itself allows in a
    username) is removed, so the result is always safe to interpolate
    into ``https://www.instagram.com/<handle>``. Capped at
    ``MAX_IG_LENGTH`` characters.
    """
    handle = strip_html(value or "").lstrip("@")
    handle = _IG_INVALID_RE.sub("", handle)
    return handle[:MAX_IG_LENGTH]


def _storage_path():  # noqa: ANN202
    return get_data_dir() / "lobby.json"


def _load_locked() -> list[dict]:
    """Return the in-memory entries, loading the JSON file on first use."""
    global _entries
    if _entries is None:
        entries: list[dict] = []
        try:
            data = json.loads(_storage_path().read_text(encoding="utf-8"))
            if isinstance(data, list):
                entries = []
                for e in data:
                    if not isinstance(e, dict):
                        continue
                    entry = {
                        "id": str(e.get("id", "")),
                        "name": str(e.get("name", "")),
                        "ig": sanitize_ig(str(e.get("ig", ""))),
                        "text": str(e.get("text", "")),
                        "ts": str(e.get("ts", "")),
                    }
                    if e.get("owner"):
                        entry["owner"] = True
                    entries.append(entry)
        except FileNotFoundError:
            entries = []
        except Exception:
            logger.debug("Lobby file unreadable; starting empty", exc_info=True)
            entries = []
        _entries = entries[-MAX_ENTRIES:]
    return _entries


def _save_locked() -> None:
    """Mirror the in-memory entries to disk (best-effort)."""
    try:
        path = _storage_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(_entries or [], ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(path)
    except Exception:
        logger.debug("Lobby save failed", exc_info=True)


def _append_locked(name: str, ig: str, text: str, owner: bool = False) -> dict:
    entry = {
        "id": uuid.uuid4().hex[:16],
        "name": name,
        "ig": ig,
        "text": text,
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    if owner:
        entry["owner"] = True
    entries = _load_locked()
    entries.append(entry)
    del entries[:-MAX_ENTRIES]
    _save_locked()
    return dict(entry)


def list_entries(limit: int) -> list[dict]:
    """Return up to *limit* entries, latest ones, in chronological
    order (oldest first) — a plaza chat reads top to bottom."""
    with _lock:
        entries = _load_locked()
        return [dict(e) for e in entries[-limit:]]


def add_guest_entry(name: str, ig: str, text: str, client_id: str) -> dict | None:
    """Append a guest entry, or None when *client_id* is rate-limited
    (one post per minute, best-effort)."""
    now = time.monotonic()
    with _lock:
        if now - _last_post_at.get(client_id, 0.0) < RATE_LIMIT_SECONDS:
            return None
        _last_post_at[client_id] = now
        return _append_locked(name, ig, text)


def add_owner_entry(ig: str, text: str) -> dict:
    """Append a post from Terry himself: name forced to Terry's,
    flagged ``owner``, never rate-limited."""
    with _lock:
        return _append_locked(TERRY_NAME, ig, strip_html(text), owner=True)


def clear_entries() -> None:
    """Delete every entry (memory and disk mirror)."""
    with _lock:
        _load_locked().clear()
        _save_locked()

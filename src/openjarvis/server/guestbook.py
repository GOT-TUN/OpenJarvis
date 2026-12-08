"""Public guestbook storage and CORS support (Terry's Room visitor book).

The guestbook is a small public visitor book: anyone may read entries
and leave one short message, while clearing the book requires the
server API key (enforced by :class:`AuthMiddleware` — only the exact
collection path is exempted there, never ``/v1/guestbook/clear``).

Entries live in memory and are mirrored to ``guestbook.json`` under the
OpenJarvis data dir on every change. Persistence is best-effort: on
hosts with an ephemeral filesystem (e.g. Render's free plan) the file
vanishes on restart and the book simply starts empty again.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timezone

from openjarvis.core.paths import get_data_dir

logger = logging.getLogger(__name__)

MAX_NAME_LENGTH = 30
MAX_MESSAGE_LENGTH = 200
MAX_ENTRIES = 500
RATE_LIMIT_SECONDS = 60.0

_TAG_RE = re.compile(r"<[^>]*>")

_lock = threading.Lock()
_entries: list[dict] | None = None
_last_post_at: dict[str, float] = {}


def strip_html(value: str) -> str:
    """Remove HTML tags (and stray angle brackets) from user text."""
    text = _TAG_RE.sub("", value or "")
    return text.replace("<", "").replace(">", "").strip()


def _storage_path():  # noqa: ANN202
    return get_data_dir() / "guestbook.json"


def _load_locked() -> list[dict]:
    """Return the in-memory entries, loading the JSON file on first use."""
    global _entries
    if _entries is None:
        entries: list[dict] = []
        try:
            data = json.loads(_storage_path().read_text(encoding="utf-8"))
            if isinstance(data, list):
                entries = [
                    {
                        "name": str(e.get("name", "")),
                        "message": str(e.get("message", "")),
                        "ts": str(e.get("ts", "")),
                    }
                    for e in data
                    if isinstance(e, dict)
                ]
        except FileNotFoundError:
            entries = []
        except Exception:
            logger.debug(
                "Guestbook file unreadable; starting empty", exc_info=True
            )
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
        logger.debug("Guestbook save failed", exc_info=True)


def list_entries(limit: int) -> list[dict]:
    """Return up to *limit* entries, newest first."""
    with _lock:
        entries = _load_locked()
        return [dict(e) for e in reversed(entries[-limit:])]


def add_entry(name: str, message: str, client_id: str) -> dict | None:
    """Append an entry and return it, or None when *client_id* is
    rate-limited (one post per minute, best-effort)."""
    now = time.monotonic()
    with _lock:
        if now - _last_post_at.get(client_id, 0.0) < RATE_LIMIT_SECONDS:
            return None
        _last_post_at[client_id] = now
        entry = {
            "name": name,
            "message": message,
            "ts": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
        }
        entries = _load_locked()
        entries.append(entry)
        del entries[:-MAX_ENTRIES]
        _save_locked()
        return dict(entry)


def clear_entries() -> None:
    """Delete every entry (memory and disk mirror)."""
    with _lock:
        _load_locked().clear()
        _save_locked()


def _is_public_room_path(path: str) -> bool:
    """Paths served to arbitrary public pages (guestbook + visitors +
    room chat + lobby)."""
    return (
        path
        in (
            "/v1/guestbook",
            "/v1/guestbook/clear",
            "/v1/visitors",
            "/v1/room-chat",
            "/v1/room-chat/clear",
            "/v1/room-chat/presence",
            "/v1/lobby",
            "/v1/lobby/clear",
        )
        or path.startswith("/v1/visitors/")
    )


class GuestbookCORSMiddleware:
    """Allow any origin to call the public room endpoints.

    Covers the guestbook, the visitor-character endpoints, the
    room chat and the lobby. The
    app-wide ``CORSMiddleware`` is pinned to the configured frontend
    origins, which cannot cover arbitrary public pages embedding the
    room. This middleware is registered after (outside) it: it answers
    preflights for these paths itself and stamps
    ``Access-Control-Allow-Origin: *`` on their responses. It never
    touches other paths.
    """

    def __init__(self, app) -> None:  # noqa: ANN001
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope.get("type") != "http" or not _is_public_room_path(
            scope.get("path", "")
        ):
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers") or []
        }
        if (
            scope.get("method") == "OPTIONS"
            and "access-control-request-method" in headers
        ):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"access-control-allow-origin", b"*"),
                        (
                            b"access-control-allow-methods",
                            b"GET, POST, DELETE, OPTIONS",
                        ),
                        (
                            b"access-control-allow-headers",
                            headers.get(
                                "access-control-request-headers",
                                "content-type, authorization",
                            ).encode("latin-1"),
                        ),
                        (b"access-control-max-age", b"86400"),
                        (b"content-length", b"0"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        async def _send_with_cors(message) -> None:  # noqa: ANN001
            if message["type"] == "http.response.start":
                filtered = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"access-control-allow-origin"
                ]
                filtered.append((b"access-control-allow-origin", b"*"))
                message = {**message, "headers": filtered}
            await send(message)

        await self.app(scope, receive, _send_with_cors)

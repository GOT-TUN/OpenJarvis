"""Visitor characters for Terry's Room: upload, storage and serving.

A visitor uploads a character image as a base64 data URL (PNG, JPEG
or WebP). The server validates it by magic bytes, downscales it to at
most 512px and stores it as a PNG (alpha preserved) in a folder under
the OpenJarvis data dir, indexed by a small JSON file. Image bytes are
also cached in memory so serving keeps working even if the data dir
is not writable.

Persistence is best-effort, mirroring the guestbook: on hosts with an
ephemeral filesystem (e.g. Render's free plan) everything vanishes on
restart and the room simply starts empty. The index only keeps
entries whose image file survived, so a partial wipe cannot leave
dangling entries.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone

from openjarvis.core.paths import get_data_dir

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_EDGE = 512
MAX_VISITORS = 100
RATE_LIMIT_SECONDS = 60.0

_DATA_URL_RE = re.compile(
    r"^data:(image/(?:png|jpeg|webp));base64,(.*)$", re.DOTALL
)

_lock = threading.Lock()
_entries: list[dict] | None = None
_image_cache: dict[str, bytes] = {}
_last_post_at: dict[str, float] = {}


class VisitorImageError(ValueError):
    """Raised when an uploaded image fails validation."""


def _index_path():  # noqa: ANN202
    return get_data_dir() / "visitors.json"


def _image_dir():  # noqa: ANN202
    return get_data_dir() / "visitor-images"


def _image_path(visitor_id: str):  # noqa: ANN202
    return _image_dir() / f"{visitor_id}.png"


def _load_locked() -> list[dict]:
    """Return the in-memory entries, loading the JSON index on first use."""
    global _entries
    if _entries is None:
        entries: list[dict] = []
        try:
            data = json.loads(_index_path().read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    visitor_id = str(item.get("id", ""))
                    # Only keep entries whose image survived with the index.
                    if visitor_id and _image_path(visitor_id).is_file():
                        entries.append(
                            {
                                "id": visitor_id,
                                "name": str(item.get("name", "")),
                                "ts": str(item.get("ts", "")),
                            }
                        )
        except FileNotFoundError:
            entries = []
        except Exception:
            logger.debug(
                "Visitors index unreadable; starting empty", exc_info=True
            )
            entries = []
        _entries = entries[-MAX_VISITORS:]
    return _entries


def _save_locked() -> None:
    """Mirror the in-memory index to disk (best-effort)."""
    try:
        path = _index_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(_entries or [], ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(path)
    except Exception:
        logger.debug("Visitors index save failed", exc_info=True)


def _delete_image_locked(visitor_id: str) -> None:
    _image_cache.pop(visitor_id, None)
    try:
        _image_path(visitor_id).unlink(missing_ok=True)
    except Exception:
        logger.debug("Visitor image delete failed", exc_info=True)


def _detect_format(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    return None


def decode_and_resize(data_url: str) -> bytes:
    """Validate a base64 image data URL; return PNG bytes at <=512px.

    Raises :class:`VisitorImageError` on any validation failure.
    """
    match = _DATA_URL_RE.match((data_url or "").strip())
    if not match:
        raise VisitorImageError("image must be a PNG, JPEG or WebP data URL")
    declared, payload = match.group(1), match.group(2)
    if len(payload) > 3_200_000:
        raise VisitorImageError("image is too large")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise VisitorImageError("image is not valid base64") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise VisitorImageError("image is too large")
    detected = _detect_format(raw)
    if detected is None or f"image/{detected}" != declared:
        raise VisitorImageError("image format does not match its content")

    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise VisitorImageError("image dimensions are too large")
            img = ImageOps.exif_transpose(img)
            if img.mode == "P":
                img = img.convert(
                    "RGBA" if "transparency" in img.info else "RGB"
                )
            elif img.mode == "LA":
                img = img.convert("RGBA")
            elif img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGB")
            img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
            out = io.BytesIO()
            img.save(out, format="PNG", optimize=True)
    except VisitorImageError:
        raise
    except Exception:
        raise VisitorImageError("image could not be decoded") from None
    return out.getvalue()


def claim_post_slot(client_id: str) -> bool:
    """Take the one-post-per-minute slot for *client_id* (best-effort)."""
    now = time.monotonic()
    with _lock:
        if now - _last_post_at.get(client_id, 0.0) < RATE_LIMIT_SECONDS:
            return False
        _last_post_at[client_id] = now
        return True


def save_visitor(name: str, png_bytes: bytes) -> dict:
    """Store a validated PNG and record its entry; returns the entry."""
    visitor_id = uuid.uuid4().hex[:16]
    entry = {
        "id": visitor_id,
        "name": name,
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with _lock:
        try:
            _image_dir().mkdir(parents=True, exist_ok=True)
            _image_path(visitor_id).write_bytes(png_bytes)
        except Exception:
            logger.debug("Visitor image save failed", exc_info=True)
        _image_cache[visitor_id] = png_bytes
        entries = _load_locked()
        entries.append(entry)
        while len(entries) > MAX_VISITORS:
            _delete_image_locked(entries.pop(0)["id"])
        _save_locked()
        return dict(entry)


def list_visitors(limit: int) -> list[dict]:
    """Return up to *limit* entries, newest first."""
    with _lock:
        entries = _load_locked()
        return [dict(e) for e in reversed(entries[-limit:])]


def get_image(visitor_id: str) -> bytes | None:
    """Return the stored PNG bytes for *visitor_id*, or None."""
    with _lock:
        known = any(e["id"] == visitor_id for e in _load_locked())
        cached = _image_cache.get(visitor_id)
    if cached is not None:
        return cached
    if not known:
        return None
    try:
        data = _image_path(visitor_id).read_bytes()
    except Exception:
        return None
    with _lock:
        _image_cache[visitor_id] = data
    return data


def delete_visitor(visitor_id: str) -> bool:
    """Delete one visitor and its image; False when the id is unknown."""
    with _lock:
        entries = _load_locked()
        kept = [e for e in entries if e["id"] != visitor_id]
        if len(kept) == len(entries):
            return False
        entries[:] = kept
        _delete_image_locked(visitor_id)
        _save_locked()
        return True


def clear_visitors() -> None:
    """Delete every visitor and image (memory, cache and disk)."""
    with _lock:
        entries = _load_locked()
        ids = [e["id"] for e in entries]
        entries.clear()
        for visitor_id in ids:
            _delete_image_locked(visitor_id)
        _save_locked()

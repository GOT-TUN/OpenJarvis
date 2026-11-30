"""Cartesia text-to-speech backend.

Uses the Cartesia REST API for high-quality, low-latency voice synthesis.
Requires CARTESIA_API_KEY environment variable or config.
"""

from __future__ import annotations

import os
from typing import List

import httpx

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_CARTESIA_API_BASE = "https://api.cartesia.ai"

# Cartesia retired the original ``sonic`` model id: the API now answers
# ``400 Model sunsetted`` for it, which surfaced as a silent "Audio not
# playing" digest. ``sonic-3`` is a supported baseline. ``CARTESIA_MODEL``
# lets users follow the next rotation without a code change.
_DEFAULT_MODEL = "sonic-3"
_CARTESIA_VERSION = "2025-04-16"


def _default_model() -> str:
    return os.environ.get("CARTESIA_MODEL", "") or _DEFAULT_MODEL


def _cartesia_synthesize(
    api_key: str,
    text: str,
    voice_id: str,
    model: str = _DEFAULT_MODEL,
    output_format: str = "mp3",
    speed: float = 1.0,
    language: str = "en",
) -> bytes:
    """Call the Cartesia TTS API and return raw audio bytes."""
    resp = httpx.post(
        f"{_CARTESIA_API_BASE}/tts/bytes",
        headers={
            "X-API-Key": api_key,
            "Cartesia-Version": _CARTESIA_VERSION,
        },
        json={
            "model_id": model,
            "transcript": text,
            "voice": {"mode": "id", "id": voice_id},
            "output_format": {
                "container": output_format,
                "sample_rate": 24000,
                # pcm_s16le, not pcm_f32le: iOS Safari's <audio> element
                # handles float WAV unreliably (playback stops early /
                # sounds distorted); 16-bit PCM WAV plays everywhere.
                "encoding": "mp3" if output_format == "mp3" else "pcm_s16le",
            },
            "language": language,
            **({"generation_config": {"speed": speed}} if speed != 1.0 else {}),
        },
        timeout=120.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Cartesia request failed (HTTP {resp.status_code}): "
            f"{resp.text[:500]}"
        )
    return resp.content


@TTSRegistry.register("cartesia")
class CartesiaTTSBackend(TTSBackend):
    """Cartesia TTS backend — fast, high-quality synthesis."""

    backend_id = "cartesia"

    def __init__(
        self, *, api_key: str = "", model: str = "", language: str = "en"
    ) -> None:
        self._api_key = api_key or os.environ.get("CARTESIA_API_KEY", "")
        self._model = model or _default_model()
        self._language = language or os.environ.get("CARTESIA_LANGUAGE", "en")

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "mp3",
        language: str = "",
    ) -> TTSResult:
        if not self._api_key:
            raise RuntimeError("CARTESIA_API_KEY not set")

        # Default to "Kosuke" — a calm Japanese male voice. The previous
        # hardcoded default ("British Butler", a0e99841-...) no longer
        # exists on Cartesia (the API answers 404 "Voice not found").
        # CARTESIA_VOICE_ID overrides the default without a code change.
        if not voice_id:
            voice_id = os.environ.get("CARTESIA_VOICE_ID", "") or (
                "ea4134d4-8cc7-413f-8035-2a4c1c588d73"
            )

        audio = _cartesia_synthesize(
            self._api_key,
            text,
            voice_id=voice_id,
            model=self._model,
            output_format=output_format,
            speed=speed,
            language=language or self._language,
        )

        return TTSResult(
            audio=audio,
            format=output_format,
            voice_id=voice_id,
            metadata={"backend": "cartesia", "model": self._model},
        )

    def available_voices(self) -> List[str]:
        if not self._api_key:
            return []
        resp = httpx.get(
            f"{_CARTESIA_API_BASE}/voices",
            headers={
                "X-API-Key": self._api_key,
                "Cartesia-Version": _CARTESIA_VERSION,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return [v["id"] for v in resp.json()]

    def health(self) -> bool:
        return bool(self._api_key)

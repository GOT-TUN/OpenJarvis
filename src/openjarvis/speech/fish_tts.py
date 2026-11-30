"""Fish Audio text-to-speech backend.

Uses the Fish Audio REST API (https://api.fish.audio/v1/tts) with a
library voice model chosen by ``reference_id``. Requires the
FISH_API_KEY environment variable. Optional: FISH_VOICE_ID overrides
the default voice, FISH_MODEL overrides the model (sent as the
``model`` header).
"""

from __future__ import annotations

import os
from typing import List

import httpx

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_FISH_API_BASE = "https://api.fish.audio"

# The "Jarvis" library voice the user picked on fish.audio.
_DEFAULT_VOICE_ID = "1ad46475db3b401186459f4db07ce081"

# s2.1-pro-free is the same model as s2.1-pro at $0 under fair-use
# limits; FISH_MODEL=s2.1-pro switches to the paid tier if it ends.
_DEFAULT_MODEL = "s2.1-pro-free"


def _default_model() -> str:
    return os.environ.get("FISH_MODEL", "") or _DEFAULT_MODEL


def _default_voice_id() -> str:
    return os.environ.get("FISH_VOICE_ID", "") or _DEFAULT_VOICE_ID


def _fish_synthesize(
    api_key: str,
    text: str,
    reference_id: str,
    model: str,
    output_format: str = "mp3",
    speed: float = 1.0,
) -> bytes:
    """Call the Fish Audio TTS API and return raw audio bytes."""
    payload: dict = {
        "text": text,
        "reference_id": reference_id or None,
        "format": output_format,
    }
    if speed != 1.0:
        payload["prosody"] = {"speed": speed}
    resp = httpx.post(
        f"{_FISH_API_BASE}/v1/tts",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "model": model,
        },
        json=payload,
        timeout=120.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Fish Audio request failed (HTTP {resp.status_code}): "
            f"{resp.text[:500]}"
        )
    return resp.content


@TTSRegistry.register("fish")
class FishTTSBackend(TTSBackend):
    """Fish Audio TTS backend — expressive voices via reference_id."""

    backend_id = "fish"

    def __init__(self, *, api_key: str = "", model: str = "") -> None:
        self._api_key = api_key or os.environ.get("FISH_API_KEY", "")
        self._model = model or _default_model()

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
            raise RuntimeError("FISH_API_KEY not set")

        reference_id = voice_id or _default_voice_id()

        audio = _fish_synthesize(
            self._api_key,
            text,
            reference_id=reference_id,
            model=self._model,
            output_format=output_format,
            speed=speed,
        )

        return TTSResult(
            audio=audio,
            format=output_format,
            voice_id=reference_id,
            # Fish Audio WAV output is 44.1 kHz PCM.
            sample_rate=44100 if output_format == "wav" else 24000,
            metadata={"backend": "fish", "model": self._model},
        )

    def available_voices(self) -> List[str]:
        return [_default_voice_id()] if self._api_key else []

    def health(self) -> bool:
        return bool(self._api_key)

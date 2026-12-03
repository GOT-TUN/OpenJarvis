"""Deepgram speech-to-text backend (cloud)."""

from __future__ import annotations

import os
from typing import List, Optional

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech._stubs import SpeechBackend, TranscriptionResult

try:
    from deepgram import DeepgramClient
except ImportError:
    DeepgramClient = None  # type: ignore[assignment, misc]


@SpeechRegistry.register("deepgram")
class DeepgramSpeechBackend(SpeechBackend):
    """Cloud speech-to-text using Deepgram API."""

    backend_id = "deepgram"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = (api_key or os.environ.get("DEEPGRAM_API_KEY", "")).strip()
        self._client = None
        if self._api_key and DeepgramClient is not None:
            self._client = DeepgramClient(api_key=self._api_key)

    def transcribe(
        self,
        audio: bytes,
        *,
        format: str = "wav",
        language: Optional[str] = None,
        hotwords: Optional[str] = None,  # accepted for interface parity; unused
    ) -> TranscriptionResult:
        """Transcribe audio using Deepgram's API."""
        if self._client is None:
            raise RuntimeError("Deepgram client not initialized (missing API key?)")

        options: dict = {"model": "nova-3", "smart_format": True}
        keyterms = [
            "ジャービス",
            "テリー",
            "テリア",
            "シマまる",
            "Muse",
            "OpenJarvis",
            "モンスト",
            "モンスターストライク",
            "iPhone",
            "LINEスタンプ",
            "楽天",
            "天気",
            "柏",
        ]
        request_options = None
        if language:
            options["language"] = language
        else:
            # Default to Japanese: the "multi" multilingual mode kept
            # mis-detecting the user's Japanese speech as English, even
            # with a language_hint. Monolingual ja mode is reliable for
            # this user, who speaks Japanese.
            options["language"] = "ja"
        options["keyterm"] = keyterms

        response = self._client.listen.v1.media.transcribe_file(
            request=audio,
            request_options=request_options,
            **options,
        )

        # Extract transcript from response
        channels = response.results.channels
        if channels and channels[0].alternatives:
            alt = channels[0].alternatives[0]
            text = alt.transcript
            confidence = getattr(alt, "confidence", None)
        else:
            text = ""
            confidence = None

        detected_lang = None
        if channels:
            detected_lang = getattr(channels[0], "detected_language", None)

        duration = getattr(response.metadata, "duration", 0.0)

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            confidence=confidence,
            duration_seconds=duration,
            segments=[],
        )

    def health(self) -> bool:
        return self._client is not None and bool(self._api_key)

    def supported_formats(self) -> List[str]:
        return ["wav", "mp3", "ogg", "flac", "webm", "m4a"]

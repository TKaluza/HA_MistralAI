"""Speech-to-Text platform for Mistral AI using Voxtral."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import wave
from collections.abc import AsyncIterable, Iterable
from typing import Any

import aiohttp
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import MistralConfigEntry
from .api import describe_error, mistral_error, read_json
from .const import (
    CONF_STT_CONTEXT_BIAS,
    CONF_STT_MODE,
    DEFAULT_STT_CONTEXT_BIAS,
    DEFAULT_STT_MODE,
    STT_CONTEXT_BIAS_MAX,
    STT_MODE_STREAM,
    STT_MODEL,
    STT_REALTIME_MODEL,
)
from .entity import STT_DEVICE, MistralEntity

_LOGGER = logging.getLogger(__name__)

# Cloud service: nothing polls, calls may run in parallel.
PARALLEL_UPDATES = 0

# Streaming: how long to wait for Mistral to open the session, and for the
# final text once all audio has been sent.
STREAM_SESSION_TIMEOUT = 10.0
STREAM_RESULT_TIMEOUT = 20.0

# A context-bias term is one word: letters, digits, "-" and "_", no spaces.
_WORD = re.compile(r"[^\W_][\w-]*", re.UNICODE)

# BCP-47 code → display name (exposed via supported_languages so HA can
# show a language picker in the Voice Assistants dialog). Keep the existing
# language choices when upgrading to Voxtral 3, which supports more languages.
LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("ar", "Arabic"),
    ("de", "German"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("zh", "Chinese"),
]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Voxtral STT entity."""
    async_add_entities([MistralSTTEntity(config_entry)])


class MistralSTTEntity(MistralEntity, SpeechToTextEntity):
    """Mistral AI / Voxtral speech-to-text — separate device from conversation entity.

    Language selection is handled entirely by the HA Voice Assistants dialog
    (Settings → Voice Assistants → Speech-to-text language). HA passes the
    selected language via SpeechMetadata.language; no duplicate setting is
    needed in the integration options.

    If no language is selected in the voice assistant (metadata.language is
    empty), Voxtral uses automatic language detection.
    """

    _device = STT_DEVICE
    _attr_name = "Mistral AI STT (Voxtral)"

    def __init__(self, entry: MistralConfigEntry) -> None:
        super().__init__(entry, "stt")

    @property
    def supported_languages(self) -> list[str]:
        """Expose supported languages so HA can show the language picker."""
        return [code for code, _ in LANGUAGE_OPTIONS]

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self,
        metadata: SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> SpeechResult:
        """Transcribe the audio HA's voice pipeline hands over.

        Batch mode (default) collects the raw PCM, wraps it in WAV and uploads
        it once the user stops speaking. Streaming mode sends the audio to
        Voxtral Realtime while the user is still speaking, so the text is
        ready almost as soon as they stop; if that fails for any reason the
        recording is uploaded the batch way instead, so a streaming problem
        never costs the user their command.

        Language comes from metadata.language, which HA populates from the
        voice assistant pipeline language setting. If empty, Voxtral will
        automatically detect the spoken language.
        """
        # Language is set in the Voice Assistants dialog; empty = auto-detect
        lang_code = (metadata.language or "").strip()
        options = getattr(self._entry, "options", None) or {}
        bias = self._context_bias(options)
        # Everything read from the stream, kept for the batch upload/fallback.
        pcm = bytearray()

        text: str | None = None
        if options.get(CONF_STT_MODE, DEFAULT_STT_MODE) == STT_MODE_STREAM:
            try:
                text = await self._transcribe_stream(
                    metadata, stream, pcm, lang_code, bias
                )
            except (HomeAssistantError, aiohttp.ClientError, ConnectionError, TimeoutError) as err:
                _LOGGER.warning(
                    "Streaming STT failed, uploading the recording instead: %s",
                    describe_error(err),
                )

        if text is None:
            # Batch mode, or the rest of the audio after a failed stream.
            async for chunk in stream:
                pcm += chunk
            if not pcm:
                _LOGGER.warning("STT: received empty audio stream")
                return SpeechResult("", SpeechResultState.ERROR)
            _LOGGER.debug(
                "STT: %d bytes PCM — rate=%s channels=%s bits=%s lang=%s",
                len(pcm),
                metadata.sample_rate,
                metadata.channel,
                metadata.bit_rate,
                lang_code or "auto",
            )
            try:
                text = await self._transcribe_batch(metadata, bytes(pcm), lang_code, bias)
            except HomeAssistantError as err:
                # The STT API reports failure through the result state, not by
                # raising; the pipeline then tells the user it did not understand.
                _LOGGER.error("Mistral STT request failed: %s", describe_error(err))
                return SpeechResult("", SpeechResultState.ERROR)

        if not text:
            _LOGGER.warning("Voxtral returned empty transcription")
            return SpeechResult("", SpeechResultState.ERROR)

        _LOGGER.debug("Voxtral transcription: %s", text)
        return SpeechResult(text, SpeechResultState.SUCCESS)

    def _context_bias(self, options: Any) -> list[str]:
        """Words from area and exposed device names, as hints for Voxtral.

        Helps Voxtral spell the names the user is likely to say. Hints must
        never break transcription, so any problem here means "no hints".
        """
        if not options.get(CONF_STT_CONTEXT_BIAS, DEFAULT_STT_CONTEXT_BIAS):
            return []
        try:
            names = [area.name for area in ar.async_get(self.hass).async_list_areas()]
            names += [
                state.name
                for state in self.hass.states.async_all()
                if async_should_expose(self.hass, "conversation", state.entity_id)
            ]
        except Exception as err:  # noqa: BLE001 - hints are optional
            _LOGGER.debug("STT: no context bias: %s", describe_error(err))
            return []
        return bias_terms(names)

    async def _transcribe_batch(
        self, metadata: SpeechMetadata, pcm: bytes, lang_code: str, bias: list[str]
    ) -> str:
        """Upload the whole recording; return the text ("" if none)."""
        # HA always delivers raw PCM frames — always wrap in a proper WAV container
        wav_bytes = _pcm_to_wav(
            pcm,
            sample_rate=int(metadata.sample_rate),
            channels=int(metadata.channel),
            sample_width=int(metadata.bit_rate) // 8,
        )

        async def send(terms: list[str]) -> str:
            def build_form() -> aiohttp.FormData:
                # A FormData can only be sent once, so a 429 retry needs a new one.
                form = aiohttp.FormData()
                form.add_field(
                    "file",
                    wav_bytes,
                    filename="audio.wav",
                    content_type="application/octet-stream",
                )
                form.add_field("model", STT_MODEL)
                if lang_code:
                    form.add_field("language", lang_code)
                for term in terms:
                    form.add_field("context_bias", term)
                return form

            # Multipart: the client sends only the Authorization header.
            async with self._client.transcribe(build_form) as resp:
                result = await read_json(resp)
            text = result.get("text")
            return text.strip() if isinstance(text, str) else ""

        try:
            return await send(bias)
        except HomeAssistantError as err:
            if not bias or getattr(err, "translation_key", None) != "api_error":
                raise
            # The hints are a nice-to-have: if Mistral rejects the request
            # with them, the plain request still gets the user their command.
            _LOGGER.warning("STT request with context bias was rejected; retrying without")
            return await send([])

    async def _transcribe_stream(
        self,
        metadata: SpeechMetadata,
        stream: AsyncIterable[bytes],
        pcm: bytearray,
        lang_code: str,
        bias: list[str],
    ) -> str:
        """Send audio to Voxtral Realtime as it arrives; return the final text.

        Every chunk read from *stream* is also appended to *pcm*, so the
        caller can fall back to a batch upload if this raises.
        """
        session: dict[str, Any] = {
            "audio_format": {
                "encoding": "pcm_s16le",
                "sample_rate": int(metadata.sample_rate),
            }
        }
        if lang_code:
            session["language"] = lang_code.split("-")[0].lower()
        if bias:
            session["context_bias"] = bias

        async with self._client.realtime_transcription(STT_REALTIME_MODEL) as ws:
            async with asyncio.timeout(STREAM_SESSION_TIMEOUT):
                while (await _next_event(ws)).get("type") != "session.created":
                    pass
            await ws.send_json({"type": "session.update", "session": session})

            async def receive() -> str:
                parts: list[str] = []
                while True:
                    event = await _next_event(ws)
                    kind = event.get("type")
                    if kind == "transcription.text.delta":
                        parts.append(str(event.get("text") or ""))
                    elif kind == "transcription.done":
                        text = event.get("text")
                        if not isinstance(text, str):
                            text = "".join(parts)
                        return text.strip()

            receiver = asyncio.create_task(receive())
            try:
                # The stream is read here, never in a task that gets
                # cancelled: whatever goes wrong with the socket, *pcm* ends
                # up holding the complete recording for the fallback.
                alive = True
                async for chunk in stream:
                    pcm.extend(chunk)
                    if not alive:
                        continue
                    if receiver.done():  # Mistral reported an error or hung up
                        alive = False
                        continue
                    try:
                        await ws.send_json(
                            {
                                "type": "input_audio.append",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    except (aiohttp.ClientError, ConnectionError) as err:
                        _LOGGER.debug("STT stream send failed: %s", describe_error(err))
                        alive = False
                if not alive:
                    if receiver.done():
                        return receiver.result()  # raises what Mistral reported
                    raise mistral_error("cannot_connect")
                await ws.send_json({"type": "input_audio.flush"})
                await ws.send_json({"type": "input_audio.end"})
                async with asyncio.timeout(STREAM_RESULT_TIMEOUT):
                    return await receiver
            finally:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)


async def _next_event(ws: Any) -> dict[str, Any]:
    """Next JSON event from the realtime socket; raise on error or close."""
    while True:
        msg = await ws.receive()
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.ERROR,
        ):
            _LOGGER.warning("Mistral realtime transcription closed early (%s)", msg.type.name)
            raise mistral_error("cannot_connect")
        if msg.type is not aiohttp.WSMsgType.TEXT:
            continue
        try:
            event = msg.json()
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error":
            # Logged, never shown: the body is Mistral's own wording.
            _LOGGER.warning("Mistral realtime transcription error: %.300s", event.get("error"))
            raise mistral_error("invalid_response")
        return event


def bias_terms(names: Iterable[str], limit: int = STT_CONTEXT_BIAS_MAX) -> list[str]:
    """Split *names* into unique single words, at most *limit*, in order.

    Mistral's context bias takes single terms, so "Kitchen lamp" becomes
    "Kitchen" and "lamp". Words under three characters and plain numbers
    carry no useful hint and are dropped.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for name in names:
        for word in _WORD.findall(name or ""):
            key = word.casefold()
            if len(word) < 3 or word.isdigit() or key in seen:
                continue
            seen.add(key)
            terms.append(word)
            if len(terms) >= limit:
                return terms
    return terms


def _pcm_to_wav(
    pcm_data: bytes, sample_rate: int, channels: int, sample_width: int
) -> bytes:
    """Wrap raw PCM bytes in a RIFF/WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()

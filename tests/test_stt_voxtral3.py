"""Voxtral 3 speech-to-text: streaming, the batch fallback and context bias."""
from __future__ import annotations

import base64
import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import aiohttp
import pytest
from homeassistant.components import stt
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
)

from custom_components.mistral_conversation import stt as stt_module
from custom_components.mistral_conversation.api import mistral_error
from custom_components.mistral_conversation.stt import bias_terms

from .conftest import BASE, load_fixture
from .helpers import attach_runtime, with_hass

META = stt.SpeechMetadata(
    language="nl",
    format=stt.AudioFormats.WAV,
    codec=stt.AudioCodecs.PCM,
    bit_rate=stt.AudioBitRates.BITRATE_16,
    sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
    channel=stt.AudioChannels.CHANNEL_MONO,
)
CHUNKS = [b"\x01\x00" * 160, b"\x02\x00" * 160, b"\x03\x00" * 160]


async def _audio():
    for chunk in CHUNKS:
        yield chunk


def _text(event: dict) -> SimpleNamespace:
    return SimpleNamespace(
        type=aiohttp.WSMsgType.TEXT, json=lambda: event, data=json.dumps(event)
    )


class FakeWS:
    """Scripted realtime socket: replies are released as the client sends."""

    def __init__(self, *, fail_on_send: int | None = None, error_after_update=False):
        self.sent: list[dict] = []
        self._fail_on_send = fail_on_send
        self._error_after_update = error_after_update
        self._queue: list[SimpleNamespace] = [
            _text({"type": "session.created", "session": {}})
        ]
        self._waiter = None

    async def send_json(self, payload: dict) -> None:
        if self._fail_on_send is not None and len(self.sent) >= self._fail_on_send:
            raise aiohttp.ClientConnectionResetError("gone")
        self.sent.append(payload)
        if payload["type"] == "session.update" and self._error_after_update:
            self._push(_text({"type": "error", "error": {"message": "nope", "code": 1}}))
        if payload["type"] == "input_audio.end":
            self._push(_text({"type": "transcription.text.delta", "text": "doe de "}))
            self._push(
                _text({"type": "transcription.done", "text": " doe de keukenlamp aan "})
            )

    def _push(self, msg: SimpleNamespace) -> None:
        self._queue.append(msg)
        if self._waiter is not None and not self._waiter.done():
            self._waiter.set_result(None)

    async def receive(self) -> SimpleNamespace:
        import asyncio

        while not self._queue:
            self._waiter = asyncio.get_running_loop().create_future()
            await self._waiter
        return self._queue.pop(0)


class _BatchResp:
    def __init__(self, text: str = "batch text") -> None:
        self._text = text

    async def json(self):
        return {"text": self._text}


def _entity(options: dict, ws: FakeWS | None = None, connect_error=None):
    """An STT entity whose client is replaced by fakes; returns (entity, calls)."""
    entry = SimpleNamespace(entry_id="entry1", options=options)
    runtime = attach_runtime(entry, MagicMock())
    calls = SimpleNamespace(models=[], forms=[], batch_errors=[])

    @asynccontextmanager
    async def realtime(model: str):
        calls.models.append(model)
        if connect_error is not None:
            raise connect_error
        yield ws

    @asynccontextmanager
    async def transcribe(build_form):
        form = build_form()
        calls.forms.append([(f[0]["name"], f[2]) for f in form._fields])
        if calls.batch_errors:
            raise calls.batch_errors.pop(0)
        yield _BatchResp()

    runtime.client.realtime_transcription = realtime
    runtime.client.transcribe = transcribe
    entity = with_hass(stt_module.MistralSTTEntity(entry), SimpleNamespace(data={}))
    return entity, calls


def _pcm_in(form: list[tuple[str, object]]) -> bytes:
    wav = dict(form)["file"]
    return wav[wav.find(b"data") + 8 :]


class BiasTermsTests(unittest.TestCase):
    def test_names_are_split_into_unique_words(self) -> None:
        self.assertEqual(
            bias_terms(["Keuken lamp", "Woonkamer", "keuken Spots", "TV 2", "Wi-Fi"]),
            ["Keuken", "lamp", "Woonkamer", "Spots", "Wi-Fi"],
        )

    def test_limit(self) -> None:
        self.assertEqual(len(bias_terms([f"word{i}" for i in range(300)])), 100)

    def test_empty_and_none_names(self) -> None:
        self.assertEqual(bias_terms(["", None]), [])  # type: ignore[list-item]


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_sends_audio_as_it_arrives_and_returns_the_final_text(self) -> None:
        ws = FakeWS()
        entity, calls = _entity({"stt_mode": "stream"}, ws)
        with patch.object(entity, "_context_bias", return_value=["Keuken", "lamp"]):
            result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.result, stt.SpeechResultState.SUCCESS)
        self.assertEqual(result.text, "doe de keukenlamp aan")
        self.assertEqual(calls.models, ["voxtral-mini-transcribe-realtime-3-1"])
        self.assertEqual(calls.forms, [])  # no batch upload
        self.assertEqual(
            ws.sent[0],
            {
                "type": "session.update",
                "session": {
                    "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
                    "language": "nl",
                    "context_bias": ["Keuken", "lamp"],
                },
            },
        )
        audio = [m for m in ws.sent if m["type"] == "input_audio.append"]
        self.assertEqual([base64.b64decode(m["audio"]) for m in audio], CHUNKS)
        self.assertEqual(
            [m["type"] for m in ws.sent[-2:]], ["input_audio.flush", "input_audio.end"]
        )

    async def test_batch_is_the_default_and_never_opens_the_socket(self) -> None:
        entity, calls = _entity({}, FakeWS())
        result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.text, "batch text")
        self.assertEqual(calls.models, [])
        fields = dict(calls.forms[0])
        self.assertEqual(fields["model"], "voxtral-small-transcribe-3-1")
        self.assertEqual(fields["language"], "nl")

    async def test_refused_connection_falls_back_to_batch(self) -> None:
        entity, calls = _entity(
            {"stt_mode": "stream"}, connect_error=mistral_error("cannot_connect")
        )
        result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.text, "batch text")
        self.assertEqual(_pcm_in(calls.forms[0]), b"".join(CHUNKS))

    async def test_socket_dying_mid_speech_falls_back_with_the_whole_recording(self) -> None:
        # session.update and the first chunk go out, the second send fails.
        entity, calls = _entity({"stt_mode": "stream"}, FakeWS(fail_on_send=2))
        result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.text, "batch text")
        self.assertEqual(_pcm_in(calls.forms[0]), b"".join(CHUNKS))

    async def test_error_event_from_mistral_falls_back_to_batch(self) -> None:
        entity, calls = _entity({"stt_mode": "stream"}, FakeWS(error_after_update=True))
        result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.text, "batch text")
        self.assertEqual(_pcm_in(calls.forms[0]), b"".join(CHUNKS))


class BatchBiasTests(unittest.IsolatedAsyncioTestCase):
    async def test_bias_terms_are_sent_with_the_upload(self) -> None:
        entity, calls = _entity({})
        with patch.object(entity, "_context_bias", return_value=["Keuken", "lamp"]):
            await entity.async_process_audio_stream(META, _audio())
        bias = [value for name, value in calls.forms[0] if name == "context_bias"]
        self.assertEqual(bias, ["Keuken", "lamp"])

    async def test_rejected_bias_is_retried_without_it(self) -> None:
        entity, calls = _entity({})
        calls.batch_errors.append(mistral_error("api_error", status="422"))
        with patch.object(entity, "_context_bias", return_value=["Keuken"]):
            result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.text, "batch text")
        self.assertEqual(len(calls.forms), 2)
        self.assertNotIn("context_bias", dict(calls.forms[1]))

    async def test_other_errors_are_not_retried(self) -> None:
        entity, calls = _entity({})
        calls.batch_errors.append(mistral_error("rate_limited"))
        with patch.object(entity, "_context_bias", return_value=["Keuken"]):
            result = await entity.async_process_audio_stream(META, _audio())
        self.assertEqual(result.result, stt.SpeechResultState.ERROR)
        self.assertEqual(len(calls.forms), 1)

    async def test_switching_the_option_off_sends_no_hints(self) -> None:
        entity, _ = _entity({"stt_context_bias": False})
        self.assertEqual(entity._context_bias(entity._entry.options), [])


async def test_context_bias_uses_areas_and_exposed_entities(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity,
    )

    ar.async_get(hass).async_create("Woonkamer")
    hass.states.async_set("light.keuken", "on", {"friendly_name": "Keuken lamp"})
    hass.states.async_set("light.geheim", "on", {"friendly_name": "Geheim ding"})
    async_expose_entity(hass, "conversation", "light.keuken", True)
    async_expose_entity(hass, "conversation", "light.geheim", False)
    engine = stt.async_get_speech_to_text_engine(
        hass, hass.states.async_entity_ids("stt")[0]
    )
    terms = engine._context_bias({})
    assert terms[0] == "Woonkamer"
    assert {"Keuken", "lamp"} <= set(terms)
    assert "Geheim" not in terms


async def test_realtime_socket_uses_the_regions_host_and_model(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    client = setup_integration.runtime_data.client
    ws = MagicMock()
    ws.close = MagicMock(side_effect=lambda: _done())
    seen = {}

    async def _done():
        seen["closed"] = True

    async def ws_connect(url, **kwargs):
        seen.update(url=url, **kwargs)
        return ws

    with patch.object(client._session, "ws_connect", ws_connect):
        async with client.realtime_transcription("m-1") as got:
            assert got is ws
    assert seen["url"] == "wss://api.mistral.ai/v1/audio/transcriptions/realtime"
    assert seen["params"] == {"model": "m-1"}
    assert seen["headers"] == {"Authorization": "Bearer sk-test-key"}
    assert seen["closed"]


@pytest.mark.parametrize(
    ("status", "key", "reauth"),
    [(401, "invalid_auth", True), (429, "rate_limited", False), (404, "api_error", False)],
)
async def test_realtime_socket_refusal_is_translated(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    status: int,
    key: str,
    reauth: bool,
) -> None:
    client = setup_integration.runtime_data.client

    async def ws_connect(url, **kwargs):
        raise aiohttp.WSServerHandshakeError(MagicMock(), (), status=status)

    with (
        patch.object(client._session, "ws_connect", ws_connect),
        patch.object(setup_integration, "async_start_reauth") as start_reauth,
        pytest.raises(Exception) as exc,
    ):
        async with client.realtime_transcription("m-1"):
            pass
    assert exc.value.translation_key == key
    assert start_reauth.called is reauth
    assert client.errors[-1]["source"] == "stt"
    assert client.errors[-1]["status"] == status


async def test_stt_options_default_to_batch_with_hints(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(
        f"{BASE}/audio/transcriptions", text=load_fixture("transcription.json")
    )
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"model": "ministral-8b-latest"}
    )
    defaults = {str(k): k.default() for k in result["data_schema"].schema if str(k).startswith("stt_")}
    assert defaults == {"stt_mode": "batch", "stt_context_bias": True}

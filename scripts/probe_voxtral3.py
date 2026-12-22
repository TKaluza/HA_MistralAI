"""Probe Voxtral 3 speech-to-text against the real Mistral API.

Usage (never in CI):  python scripts/probe_voxtral3.py
The API key comes from the MISTRAL_API_KEY environment variable or from a
``.env`` file in the repo root (``MISTRAL_API_KEY=...``; .env is git-ignored).
It is never printed or written. Optional: PROBE_REGION=eu|us.

COST: one short text-to-speech request (the test sentence), four batch
transcriptions and one realtime transcription of about three seconds of
audio: well under one cent.

What it answers, one line each:

* does ``voxtral-small-transcribe-3-1`` accept our batch upload?
* which context-bias form field shape is accepted (one field per term, or one
  comma-separated field)?
* does ``voxtral-mini-transcribe-realtime-3-1`` accept the session the
  integration sends (16 kHz PCM, language, context bias), and how long after
  the last audio chunk does the final text arrive?
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import struct
import sys
import time
import wave
from pathlib import Path
from typing import Any

import aiohttp

ROOT = Path(__file__).resolve().parent.parent


BASES = {
    "global": "https://api.mistral.ai/v1",
    "eu": "https://api.eu.mistral.ai/v1",
    "us": "https://api.us.mistral.ai/v1",
}
BATCH_MODEL = "voxtral-small-transcribe-3-1"
REALTIME_MODEL = "voxtral-mini-transcribe-realtime-3-1"
TTS_MODEL = "voxtral-mini-tts-3-1"
TTS_VOICE = "en_paul_neutral"
SENTENCE = "Schalte die Küchenlampe im Wohnzimmer ein."
LANGUAGE = "de"
BIAS = ["Küchenlampe", "Wohnzimmer", "Stehlampe", "Flur"]


def _key() -> str:
    key = os.environ.get("MISTRAL_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "MISTRAL_API_KEY":
                key = value.strip().strip("\"'")
    return key


def _to_16k_mono(wav_bytes: bytes) -> bytes:
    """Decode a 16-bit WAV and resample (linear) to 16 kHz mono PCM."""
    # Mistral's streamed WAV can carry a placeholder length; read the header
    # by hand instead of trusting it.
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        rate, channels = wf.getframerate(), wf.getnchannels()
    data = wav_bytes[wav_bytes.find(b"data") + 8 :]
    data = data[: len(data) - len(data) % (2 * channels)]
    samples = struct.unpack(f"<{len(data) // 2}h", data)[::channels]
    step = rate / 16000
    out = []
    for i in range(int(len(samples) / step)):
        pos = i * step
        left = int(pos)
        right = min(left + 1, len(samples) - 1)
        out.append(int(samples[left] + (samples[right] - samples[left]) * (pos - left)))
    return struct.pack(f"<{len(out)}h", *out)


def _wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return buf.getvalue()


async def _body(resp: aiohttp.ClientResponse) -> str:
    return (await resp.text())[:300].replace("\n", " ")


async def _batch(
    session: aiohttp.ClientSession, base: str, auth: dict, wav: bytes, label: str,
    bias_fields: list[tuple[str, str]],
) -> None:
    form = aiohttp.FormData()
    form.add_field("file", wav, filename="audio.wav", content_type="application/octet-stream")
    form.add_field("model", BATCH_MODEL)
    form.add_field("language", LANGUAGE)
    for name, value in bias_fields:
        form.add_field(name, value)
    start = time.monotonic()
    async with session.post(f"{base}/audio/transcriptions", headers=auth, data=form) as resp:
        took = time.monotonic() - start
        if resp.status == 200:
            text = (await resp.json()).get("text")
            print(f"batch {label:<28} HTTP 200  {took:4.1f}s  {text!r}")
        else:
            print(f"batch {label:<28} HTTP {resp.status}  {await _body(resp)}")


async def _realtime(
    session: aiohttp.ClientSession, base: str, auth: dict, pcm: bytes, with_bias: bool
) -> None:
    label = "realtime " + ("with bias" if with_bias else "without bias")
    url = base.replace("https://", "wss://", 1) + "/audio/transcriptions/realtime"
    try:
        ws = await session.ws_connect(url, params={"model": REALTIME_MODEL}, headers=auth)
    except aiohttp.WSServerHandshakeError as err:
        print(f"{label:<34} refused: HTTP {err.status}")
        return
    async with ws:
        settings: dict[str, Any] = {
            "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
            "language": LANGUAGE,
        }
        if with_bias:
            settings["context_bias"] = BIAS
        seen: list[str] = []
        ended: float | None = None
        first_delta: float | None = None
        sent_all = asyncio.Event()

        async def send() -> None:
            nonlocal ended
            await ws.send_json({"type": "session.update", "session": settings})
            # 100 ms chunks at real-time speed, like a microphone.
            for i in range(0, len(pcm), 3200):
                await ws.send_json(
                    {
                        "type": "input_audio.append",
                        "audio": base64.b64encode(pcm[i : i + 3200]).decode(),
                    }
                )
                await asyncio.sleep(0.1)
            await ws.send_json({"type": "input_audio.flush"})
            await ws.send_json({"type": "input_audio.end"})
            ended = time.monotonic()
            sent_all.set()

        sender = asyncio.create_task(send())
        try:
            async with asyncio.timeout(40):
                async for msg in ws:
                    if msg.type is not aiohttp.WSMsgType.TEXT:
                        continue
                    event = msg.json()
                    kind = event.get("type")
                    if kind not in seen:
                        seen.append(kind)
                    if kind == "transcription.text.delta" and first_delta is None:
                        first_delta = time.monotonic()
                    if kind == "error":
                        print(f"{label:<34} error event: {str(event.get('error'))[:300]}")
                        return
                    if kind == "transcription.done":
                        await sent_all.wait()
                        assert ended is not None
                        wait = time.monotonic() - ended
                        early = (
                            "first text before the audio ended"
                            if first_delta is not None and first_delta < ended
                            else "no text before the audio ended"
                        )
                        print(
                            f"{label:<34} done {wait:4.2f}s after last audio; {early}\n"
                            f"{'':<34} text: {event.get('text')!r}\n"
                            f"{'':<34} events: {', '.join(seen)}"
                        )
                        return
            print(f"{label:<34} socket closed without transcription.done; events: {seen}")
        except TimeoutError:
            print(f"{label:<34} timed out; events: {seen}")
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


async def main() -> int:
    key = _key()
    if not key:
        print("No MISTRAL_API_KEY in the environment or in .env")
        return 2
    region = os.environ.get("PROBE_REGION", "global")
    base = BASES[region]
    auth = {"Authorization": f"Bearer {key}"}
    print(f"region: {region}   sentence: {SENTENCE!r}")

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
        async with session.post(
            f"{base}/audio/speech",
            headers=auth,
            json={
                "model": TTS_MODEL,
                "input": SENTENCE,
                "voice_id": TTS_VOICE,
                "response_format": "wav",
            },
        ) as resp:
            if resp.status != 200:
                print(f"TTS for the test audio failed: HTTP {resp.status}  {await _body(resp)}")
                return 1
            audio = base64.b64decode((await resp.json()).get("audio_data", ""))
        pcm = _to_16k_mono(audio)
        print(f"test audio: {len(pcm) / 32000:.1f}s of 16 kHz PCM")

        wav = _wav(pcm)
        await _batch(session, base, auth, wav, "no bias", [])
        await _batch(
            session, base, auth, wav, "bias: one field per term",
            [("context_bias", term) for term in BIAS],
        )
        await _batch(
            session, base, auth, wav, "bias: comma-separated", [("context_bias", ",".join(BIAS))]
        )
        await _batch(
            session, base, auth, wav, "bias: context_bias[] fields",
            [("context_bias[]", term) for term in BIAS],
        )
        await _realtime(session, base, auth, pcm, with_bias=False)
        await _realtime(session, base, auth, pcm, with_bias=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

"""Constants for the Mistral AI Conversation integration."""

DOMAIN = "mistral_conversation"

# ---------------------------------------------------------------------------
# Config keys
# ---------------------------------------------------------------------------
CONF_MODEL = "model"
CONF_PROMPT = "prompt"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_WEB_SEARCH = "web_search"
CONF_WEB_SEARCH_MODE = "web_search_mode"
CONF_WEB_SEARCH_TRIGGER = "web_search_trigger"
CONF_TTS_MODE = "tts_mode"
# Lives in entry.data (next to the API key), not in the options: it decides which
# host validates the key.
CONF_API_REGION = "api_region"
CONF_TTS_GAIN_DB = "tts_gain_db"
CONF_STT_MODE = "stt_mode"
CONF_STT_CONTEXT_BIAS = "stt_context_bias"
# Note: device control uses HA's native CONF_LLM_HASS_API from homeassistant.const

# tts_mode values
TTS_MODE_STREAM = "stream"
TTS_MODE_BATCH = "batch"
TTS_MODES = [TTS_MODE_STREAM, TTS_MODE_BATCH]

# stt_mode values. Batch uploads the recording after the user stops speaking;
# stream sends the audio to Voxtral Realtime while the user is still speaking
# (faster, but about twice the price per minute).
STT_MODE_BATCH = "batch"
STT_MODE_STREAM = "stream"
STT_MODES = [STT_MODE_BATCH, STT_MODE_STREAM]

# web_search_mode values
#   model  — the model decides per turn by calling a `web_search` tool. Keeps
#            HA tools available, so one turn can both search and control devices.
#   always — legacy behaviour: every turn goes to the Conversations API (no HA tools).
WEB_SEARCH_MODE_MODEL = "model"
WEB_SEARCH_MODE_ALWAYS = "always"
WEB_SEARCH_MODES = [WEB_SEARCH_MODE_MODEL, WEB_SEARCH_MODE_ALWAYS]

# Name of the synthetic function tool the model calls to request a web search.
# Mistral's built-in {"type": "web_search"} tool is NOT accepted by
# /v1/chat/completions (HTTP 400 "WebSearchTool connector is not supported",
# code 1800) even though the API reference lists it in the `tools` union — it is
# only honoured on /v1/agents and /v1/conversations. So we expose web search as
# an ordinary function tool and service the call ourselves via the Conversations API.
WEB_SEARCH_TOOL_NAME = "web_search"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "mistral-5-nano"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7  # Mistral range: 0.0–1.0
DEFAULT_WEB_SEARCH = False
DEFAULT_WEB_SEARCH_MODE = WEB_SEARCH_MODE_MODEL
# Optional comma-separated trigger phrases. When non-empty they are LEADING:
# an utterance starting with one of them is sent straight to the Conversations API
# (phrase stripped), and anything else skips web search entirely. Empty (the
# default) leaves routing to `web_search_mode`. Opt-in by design — trigger
# phrases are language-specific, so shipping a list would only fit some users.
DEFAULT_WEB_SEARCH_TRIGGER = ""
DEFAULT_TTS_VOICE = "en_paul_neutral"
DEFAULT_TTS_MODE = TTS_MODE_STREAM
# Volume boost for spoken replies, in dB. Mistral's /v1/audio/speech has no
# volume parameter, so the integration scales the audio itself. 0 = unchanged.
DEFAULT_TTS_GAIN_DB = 0
DEFAULT_STT_MODE = STT_MODE_BATCH
DEFAULT_STT_CONTEXT_BIAS = True
TTS_GAIN_DB_MAX = 12

DEFAULT_PROMPT = (
    "You are a helpful voice assistant for a smart home called {{ ha_name }}.\n"
    "Answer in the same language the user speaks.\n"
    "Be concise and friendly.\n"
    "For straightforward home control commands, briefly confirm the action "
    "taken without asking follow-up questions.\n"
    "What you hear comes from speech recognition and may contain mistakes: if a "
    "word makes no sense but sounds like a device or room in the home, assume "
    "that one is meant.\n"
    "If it is unclear what is meant (several devices or rooms fit, a needed "
    "detail is missing, or you did not understand), do not guess: ask one short "
    "question and name the options.\n"
    "The microphone only stays open when your reply ends with a question mark. "
    "So end your reply with the question whenever you need an answer, and never "
    "add a question after a finished command or answer.\n"
    "Your responses are read aloud by text-to-speech, so reply in plain text.\n"
    "Do not use markdown formatting that cannot be read aloud, such as "
    "asterisks for bold, underscores for italics, backticks, bullet lists, emojis, "
    "or headers.\n"
    "Today is {{ now().strftime('%A, %B %d, %Y') }}."
)

# ---------------------------------------------------------------------------
# Available chat models
# Ordered by suitability for home automation (fast + instruction-following first)
#
# Status verified against Mistral's model lifecycle docs, September 2026
# (Mistral 5 added December 2026):
#   - "-latest" aliases always resolve to Mistral's current model for that
#     name, so they track new releases automatically (e.g. mistral-large-latest
#     now serves Mistral Large 3, ministral-8b-latest now serves the Ministral 3
#     generation). Only dated/pinned model IDs (e.g. mistral-medium-2505) go
#     stale — avoid pinning those in this list.
#   - "open-mistral-nemo" (Mistral Nemo 12B) is deprecated & retired per
#     Mistral's model lifecycle table and has been removed from this list.
#     Existing configs still set to it should switch to ministral-8b-latest
#     or ministral-3b-latest.
#   - "ministral-14b-latest" (Ministral 3 14B, released December 2025) is new:
#     the largest model in the Ministral 3 edge family, comparable in quality
#     to the old Mistral Small 3.2 but still cheap and fast.
#   - Free/"Experiment" tier API keys get rate-limited trial access to all
#     models per Mistral's own docs, but Mistral does not publish which
#     models get throttled or blocked first, or exactly how hard. In
#     practice the pricier models (Medium, Large) are the ones most likely
#     to hit those limits on a free-tier key — see the model dropdown in the
#     options dialog for a per-model note.
#   - "mistral-5-nano" / "mistral-5-flash" (Mistral 5, 2026-12-17, public
#     preview) added 2026-12-18 — function-calling and agents-conversations
#     per docs.mistral.ai; plain IDs track 5.x, mistral-5-0-* is the pinned alias.
# ---------------------------------------------------------------------------
CHAT_MODELS = [
    "ministral-8b-latest",  # Best for HA: fast, great instruction following, low cost
    "ministral-3b-latest",  # Ultra-fast, lightweight, simple commands
    "ministral-14b-latest",  # New (Ministral 3, Dec 2025): strongest small/edge model
    "mistral-5-nano",  # Mistral 5 Nano (Dec 2026): fast & cheap MoE, 1M context
    "mistral-small-latest",  # Balanced: speed + quality (Mistral Small 4)
    "mistral-5-flash",  # Mistral 5 Flash (Dec 2026): frontier reasoning, agentic
    "mistral-medium-latest",  # Web search capable via Conversations API; pricier — often rate-limited on free-tier keys
    "mistral-large-latest",  # Most capable, best for complex reasoning; pricier — often rate-limited on free-tier keys
]

# Models that support the Agents/Conversations API (required for web search)
AGENT_CAPABLE_MODELS = [
    "mistral-small-latest",
    "mistral-medium-latest",
    "mistral-large-latest",
    "mistral-5-nano",
    "mistral-5-flash",
]


def supports_web_search(model: str, region: str | None = None) -> bool:
    """True when *model* can use web search (Agents/Conversations API).

    Web search is treated as unavailable on the regional endpoints until
    ``POST /v1/conversations`` has been verified there: Mistral's docs say
    nothing about it, and sending it to the global host instead would defeat
    the point of choosing a region.
    """
    if region not in (None, REGION_GLOBAL):
        return False
    return any(model.startswith(m) for m in AGENT_CAPABLE_MODELS)


# Verified against api.mistral.ai on 2026-12-22: POST /v1/conversations with the
# web_search tool is refused for the Mistral 5 models ("Model mistral-5-nano
# currently does not support builtin connectors", HTTP 400, code 3004), while
# Mistral Small, Medium and Large run it. So when the chat model cannot run the
# search itself, the search request is sent to WEB_SEARCH_FALLBACK_MODEL; the
# chat model still decides when to search and still writes the spoken answer
# in the "let the model decide" mode.
WEB_SEARCH_CONNECTOR_MODELS = [
    "mistral-small-latest",
    "mistral-medium-latest",
    "mistral-large-latest",
]
WEB_SEARCH_FALLBACK_MODEL = "mistral-small-latest"


# Mistral 5 thinks before it answers. Measured against api.mistral.ai on
# 2026-12-22 with a one-device command: about 0.9 s by default, about 0.5 s
# with reasoning_effort "low". "none" is refused for these models (HTTP 400,
# supported values: low, high), and the other models are left at their default.
REASONING_EFFORT_BY_MODEL_PREFIX = {"mistral-5": "low"}


def reasoning_effort(model: str) -> str | None:
    """The reasoning_effort to send for chat model *model*; None sends nothing."""
    for prefix, effort in REASONING_EFFORT_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return effort
    return None


# Mistral 5 refuses a temperature (HTTP 400, code 3051: "temperature is
# controlled by reasoning_effort for this model; omit it or use 1.0"; checked
# against api.mistral.ai on 2026-12-22), so it is left out for these models.
NO_TEMPERATURE_MODEL_PREFIXES = ("mistral-5",)


def supports_temperature(model: str) -> bool:
    """False when Mistral refuses a temperature for chat model *model*."""
    return not model.startswith(NO_TEMPERATURE_MODEL_PREFIXES)


def web_search_model(model: str) -> str:
    """The model that runs the web search for chat model *model*."""
    if any(model.startswith(m) for m in WEB_SEARCH_CONNECTOR_MODELS):
        return model
    return WEB_SEARCH_FALLBACK_MODEL

# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------
# Voxtral 3.1 (released 2026-12-21). Checked against api.mistral.ai and
# api.eu.mistral.ai on 2026-12-22: same request and response shapes as 3.0.
STT_MODEL = "voxtral-mini-transcribe-3-1"
STT_REALTIME_MODEL = "voxtral-mini-transcribe-realtime-3-1"
# Mistral accepts up to 100 context-bias terms per transcription.
STT_CONTEXT_BIAS_MAX = 100

# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
# Voxtral TTS 3.1. Verified against api.mistral.ai (2026-12): it accepts both the
# old preset slugs (en_paul_neutral) and the voice ids from /v1/audio/voices,
# while voxtral-mini-tts-2603 rejects most of the listed voices ("voice is not
# supported for speech v1"). Request and response shapes are unchanged.
TTS_MODEL = "voxtral-mini-tts-3-1"

# Languages offered for Voxtral TTS: the nine of the previous model plus every
# language Mistral ships a Voxtral 3 preset voice for. This is about the words
# the model knows, not about accents: a voice speaks every one of these
# languages, but with its own accent. The voices themselves come from the
# account (see _voices.py and MistralTTSEntity.async_refresh_voices).
TTS_LANGUAGES = [
    "en", "fr", "es", "pt", "it", "nl", "de", "hi", "ar",
    "ca", "hu", "ja", "ko", "nb", "pl", "ro", "ru", "tr", "uk", "vi", "zh",
]

# --- Streaming ----------------------------------------------------------
# Cap on concurrently in-flight Mistral TTS requests (one per sentence).
# Bounds memory and outbound concurrency if the LLM emits many sentences in
# a burst.
TTS_MAX_INFLIGHT_SENTENCES = 2

# Don't fire TTS for sentences shorter than this — avoids spamming the API
# on stray "OK." or single-word fragments and waiting on TTFB for nothing.
TTS_MIN_SENTENCE_CHARS = 12

# Standard PCM-WAV header size for Mistral's streaming WAV: RIFF(8) + WAVE(4)
# + fmt subchunk(24) + data subchunk header(8) = 44 bytes. Verified
# empirically against api.mistral.ai with response_format=wav, stream=true.
TTS_WAV_HEADER_SIZE = 44

# Silence (zero PCM samples) inserted between sentences in streaming mode to
# give natural pauses at sentence boundaries. Without it, the per-sentence
# requests concatenate with no audible gap because each Mistral call ends
# right at the last phoneme. Mistral's streaming WAV is 24 kHz × 16-bit ×
# mono = 48000 bytes / second, so 14400 bytes ≈ 300 ms of silence — within
# the natural 200–400 ms range of a human inter-sentence pause.
TTS_INTER_SENTENCE_SILENCE_BYTES = 14_400

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
MISTRAL_API_BASE = "https://api.mistral.ai/v1"

# Regional inference (https://docs.mistral.ai/inference/regional-inference):
# 1.1x the list price, only models hosted in that region, and no Agents, Batch
# or Files API.
REGION_GLOBAL = "global"
REGION_EU = "eu"
REGION_US = "us"
API_REGIONS = [REGION_GLOBAL, REGION_EU, REGION_US]
DEFAULT_API_REGION = REGION_GLOBAL
REGION_BASES = {
    REGION_GLOBAL: MISTRAL_API_BASE,
    REGION_EU: "https://api.eu.mistral.ai/v1",
    REGION_US: "https://api.us.mistral.ai/v1",
}


def api_base(region: str | None) -> str:
    """Base URL for *region*; a missing or unknown region means global."""
    return REGION_BASES.get(region or DEFAULT_API_REGION, MISTRAL_API_BASE)

# Max tool-call round-trips to prevent infinite loops
MAX_TOOL_ITERATIONS = 10

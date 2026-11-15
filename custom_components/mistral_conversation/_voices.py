"""Labels and ordering for the voice picker (stdlib only, no Home Assistant).

Mistral's preset voices are named ``<language>_<speaker>_<emotion>``, for
example ``en_paul_angry``. Shown as-is that is a long, unfriendly list, so
presets get a readable label (``Paul – Angry (English)``). Voices with a
free-form name (the Voxtral 3 presets such as ``Heidi``, and custom voices made
in Mistral Studio) keep their name and get their language added when Mistral
reports one (``Heidi (German)``).

Only the label changes; the ``voice_id`` sent to Mistral is never touched.
"""
from __future__ import annotations

import re

# Language part of a preset slug -> readable name. Unknown codes stay as-is.
_LANGUAGE_NAMES = {
    "en": "English",
    "gb": "British English",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "de": "German",
    "hi": "Hindi",
    "ar": "Arabic",
    "ca": "Catalan",
    "hu": "Hungarian",
    "ja": "Japanese",
    "ko": "Korean",
    "no": "Norwegian",
    "pl": "Polish",
    "ro": "Romanian",
    "ru": "Russian",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Chinese",
}
# Region part of a voice's language code ("en_us", "en_GB") -> readable name.
_REGION_NAMES = {"us": "US", "gb": "UK", "fr": "France"}

_PRESET_SLUG = re.compile(r"^([a-z]{2})_([a-z]+)_([a-z]+)$")


def _parse_preset(name: str) -> tuple[str, str, str] | None:
    """Return (language, speaker, emotion) for a preset slug, else None."""
    match = _PRESET_SLUG.match(name)
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3)


def _language_label(code: object) -> str:
    """Readable name for a voice language code such as ``de`` or ``en_GB``."""
    if not isinstance(code, str) or not code:
        return ""
    language, _, region = code.replace("-", "_").lower().partition("_")
    name = _LANGUAGE_NAMES.get(language, language)
    # "French, France" says nothing; a region is only worth showing for English.
    if language == "en" and region in _REGION_NAMES:
        return f"{name}, {_REGION_NAMES[region]}"
    return name


def voice_label(name: str, languages: object = None) -> str:
    """Return the picker label for a voice name.

    *languages* is the voice's ``languages`` list from Mistral, if any; the
    first one is added to names that do not already carry a language.
    """
    parsed = _parse_preset(name)
    if parsed is None:
        language = _language_label(languages[0]) if isinstance(languages, list) and languages else ""
        return f"{name} ({language})" if language else name
    language, speaker, emotion = parsed
    language_name = _LANGUAGE_NAMES.get(language, language)
    return f"{speaker.title()} – {emotion.title()} ({language_name})"


def _sort_key(name: str) -> tuple:
    parsed = _parse_preset(name)
    if parsed is None:
        # Custom voices first, alphabetically.
        return (0, name.casefold(), "", 0, "")
    language, speaker, emotion = parsed
    # Presets after that: by speaker, then language, "neutral" first.
    return (1, speaker, language, emotion != "neutral", emotion)


def build_voice_list(items: list[dict]) -> list[tuple[str, str]]:
    """Turn the account's voice items into sorted ``(voice_id, label)`` pairs.

    Items without an ``id`` are skipped. A voice without a ``name`` is shown
    under its id.
    """
    voices = [
        (item["id"], item.get("name") or item["id"], item.get("languages"))
        for item in items
        if item.get("id")
    ]
    voices.sort(key=lambda voice: _sort_key(voice[1]))
    return [
        (voice_id, voice_label(name, languages)) for voice_id, name, languages in voices
    ]

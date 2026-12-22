"""Every translation file has exactly the keys and placeholders of strings.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers.translation import async_get_translations
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.mistral_conversation.const import DOMAIN

COMPONENT = (
    Path(__file__).resolve().parent.parent
    / "custom_components"
    / "mistral_conversation"
)
LANGUAGES = ("de", "en", "fr", "nl")


def _texts(path: Path) -> dict[str, str]:
    """Flatten a translation file to {"config.step.user.title": text}."""
    flat: dict[str, str] = {}

    def walk(node: dict, prefix: str) -> None:
        for key, value in node.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(value, f"{name}.")
            else:
                flat[name] = value

    walk(json.loads(path.read_text(encoding="utf-8")), "")
    return flat


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", text))


SOURCE = _texts(COMPONENT / "strings.json")


def test_the_shipped_languages_are_the_expected_ones() -> None:
    files = {p.stem for p in (COMPONENT / "translations").glob("*.json")}
    assert files == set(LANGUAGES)


@pytest.mark.parametrize("language", LANGUAGES)
def test_translation_is_complete(language: str) -> None:
    texts = _texts(COMPONENT / "translations" / f"{language}.json")
    assert texts.keys() == SOURCE.keys()
    for key, text in texts.items():
        assert text.strip(), key
        assert _placeholders(text) == _placeholders(SOURCE[key]), key


def test_english_equals_strings_json() -> None:
    assert _texts(COMPONENT / "translations" / "en.json") == SOURCE


async def test_home_assistant_loads_the_german_texts(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    """The dialog and the spoken errors are German when the language is "de"."""
    for category, key, start in (
        ("options", "step.settings.data.stt_mode", "Modus der Spracherkennung"),
        ("exceptions", "cannot_connect.message", "Mistral ist gerade nicht"),
    ):
        texts = await async_get_translations(hass, "de", category, {DOMAIN})
        assert texts[f"component.{DOMAIN}.{category}.{key}"].startswith(start)

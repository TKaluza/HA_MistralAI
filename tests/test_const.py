"""Tests for static data and defaults in ``const.py``.

``const.py`` is pure stdlib so no HA stubs are needed; we load it directly
via ``importlib.util`` to bypass the package ``__init__``.
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import ModuleType


def _load_const() -> ModuleType:
    repo_root = Path(__file__).resolve().parent.parent
    path = (
        repo_root / "custom_components" / "mistral_conversation" / "const.py"
    )
    spec = importlib.util.spec_from_file_location("mistral_const_uut", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load const module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load_const()


class DefaultsConsistencyTests(unittest.TestCase):
    """Defaults must reference values that exist in their respective lists."""

    def test_default_model_in_chat_models(self) -> None:
        self.assertIn(C.DEFAULT_MODEL, C.CHAT_MODELS)

    def test_default_tts_mode_in_tts_modes(self) -> None:
        self.assertIn(C.DEFAULT_TTS_MODE, C.TTS_MODES)

    def test_tts_modes_contains_both_values(self) -> None:
        self.assertSetEqual(set(C.TTS_MODES), {"stream", "batch"})

    def test_default_temperature_in_mistral_range(self) -> None:
        self.assertGreaterEqual(C.DEFAULT_TEMPERATURE, 0.0)
        self.assertLessEqual(C.DEFAULT_TEMPERATURE, 1.0)

    def test_default_max_tokens_positive(self) -> None:
        self.assertGreater(C.DEFAULT_MAX_TOKENS, 0)


class TtsConfigurationTests(unittest.TestCase):
    """Language list and streaming tunables must be sensibly populated."""

    def test_tts_languages_cover_the_old_nine_and_the_voxtral_3_presets(self) -> None:
        self.assertSetEqual(
            set(C.TTS_LANGUAGES),
            {"en", "fr", "es", "pt", "it", "nl", "de", "hi", "ar"}
            | {"ca", "hu", "ja", "ko", "nb", "pl", "ro", "ru", "tr", "uk", "vi", "zh"},
        )

    def test_tts_model_is_voxtral_3(self) -> None:
        self.assertEqual(C.TTS_MODEL, "voxtral-mini-tts-3-1")

    def test_tts_languages_unique(self) -> None:
        self.assertEqual(len(C.TTS_LANGUAGES), len(set(C.TTS_LANGUAGES)))

    def test_default_tts_voice_is_a_preset_slug(self) -> None:
        """The built-in default is a ``<lang>_<name>_<emotion>`` preset slug."""
        self.assertGreaterEqual(C.DEFAULT_TTS_VOICE.count("_"), 2)

    def test_max_inflight_positive(self) -> None:
        self.assertGreater(C.TTS_MAX_INFLIGHT_SENTENCES, 0)

    def test_min_sentence_chars_positive(self) -> None:
        self.assertGreater(C.TTS_MIN_SENTENCE_CHARS, 0)

    def test_wav_header_size_pinned_to_44(self) -> None:
        """Locks the empirically verified value. If Mistral changes the WAV
        envelope and this fires, the streaming path needs revisiting."""
        self.assertEqual(C.TTS_WAV_HEADER_SIZE, 44)

    def test_inter_sentence_silence_in_natural_pause_range(self) -> None:
        """Silence between sentences should be 100–500 ms — outside that
        window the speech sounds either rushed or disjointed. Mistral's
        streaming WAV is 24 kHz × 16-bit × mono, so 1 s = 48000 bytes."""
        bytes_per_sec = 24000 * 2  # 24 kHz, int16 mono
        ms = (C.TTS_INTER_SENTENCE_SILENCE_BYTES * 1000) // bytes_per_sec
        self.assertGreaterEqual(ms, 100)
        self.assertLessEqual(ms, 500)

    def test_inter_sentence_silence_is_sample_aligned(self) -> None:
        """Byte count must be even so the zeros pack cleanly into int16
        samples (otherwise we'd misalign subsequent audio)."""
        self.assertEqual(C.TTS_INTER_SENTENCE_SILENCE_BYTES % 2, 0)


class AgentCapableModelsTests(unittest.TestCase):
    def test_includes_medium_and_large(self) -> None:
        self.assertIn("mistral-medium-latest", C.AGENT_CAPABLE_MODELS)
        self.assertIn("mistral-large-latest", C.AGENT_CAPABLE_MODELS)

    def test_includes_mistral_5(self) -> None:
        """Mistral 5 (2026-12-17) serves the Conversations API as well."""
        for model in ("mistral-5-nano", "mistral-5-flash"):
            self.assertIn(model, C.CHAT_MODELS)
            self.assertIn(model, C.AGENT_CAPABLE_MODELS)


class ApiConstantsTests(unittest.TestCase):
    def test_api_base_uses_https(self) -> None:
        self.assertTrue(C.MISTRAL_API_BASE.startswith("https://"))

    def test_api_base_no_trailing_slash(self) -> None:
        # Endpoints are appended as f"{BASE}/audio/speech", so a trailing
        # slash would produce a double-slash URL.
        self.assertFalse(C.MISTRAL_API_BASE.endswith("/"))

    def test_max_tool_iterations_positive(self) -> None:
        self.assertGreater(C.MAX_TOOL_ITERATIONS, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_supports_web_search() -> None:
    from custom_components.mistral_conversation.const import supports_web_search

    assert supports_web_search("mistral-small-latest")
    assert supports_web_search("mistral-medium-latest")
    assert supports_web_search("mistral-large-latest")
    assert supports_web_search("mistral-5-nano")
    assert supports_web_search("mistral-5-flash")
    assert not supports_web_search("ministral-14b-latest")
    assert not supports_web_search("ministral-8b-latest")


# ---------------------------------------------------------------------------
# Regional inference (#84)
# ---------------------------------------------------------------------------


def test_region_bases_cover_every_region() -> None:
    assert C.API_REGIONS == ["global", "eu", "us"]
    assert set(C.REGION_BASES) == set(C.API_REGIONS)
    assert C.REGION_BASES["global"] == C.MISTRAL_API_BASE
    assert C.REGION_BASES["eu"] == "https://api.eu.mistral.ai/v1"
    assert C.REGION_BASES["us"] == "https://api.us.mistral.ai/v1"
    for base in C.REGION_BASES.values():
        assert base.startswith("https://")
        assert not base.endswith("/")


def test_api_base_defaults_to_global() -> None:
    assert C.DEFAULT_API_REGION == "global"
    assert C.api_base(None) == C.MISTRAL_API_BASE
    assert C.api_base("") == C.MISTRAL_API_BASE
    assert C.api_base("mars") == C.MISTRAL_API_BASE
    assert C.api_base("eu") == "https://api.eu.mistral.ai/v1"


def test_web_search_is_unavailable_on_regional_endpoints() -> None:
    for region in (None, "global"):
        assert C.supports_web_search("mistral-small-latest", region)
        assert C.supports_web_search("mistral-5-nano", region)
        assert C.supports_web_search("mistral-5-flash", region)
        assert not C.supports_web_search("ministral-8b-latest", region)
    for region in ("eu", "us"):
        for model in (
            "mistral-small-latest",
            "mistral-medium-latest",
            "mistral-large-latest",
            "mistral-5-nano",
            "mistral-5-flash",
        ):
            assert not C.supports_web_search(model, region)


def test_web_search_model_falls_back_for_models_without_connectors() -> None:
    """Mistral 5 refuses the built-in web search; Mistral Small runs it instead."""
    for model in ("mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"):
        assert C.web_search_model(model) == model
    for model in ("mistral-5-nano", "mistral-5-flash", "mistral-5-0-nano"):
        assert C.web_search_model(model) == "mistral-small-latest"


def test_default_prompt_asks_when_unclear_and_ends_with_the_question() -> None:
    prompt = C.DEFAULT_PROMPT
    assert "do not guess: ask one short question" in prompt
    assert "ends with a question mark" in prompt
    assert "never add a question after a finished command" in prompt
    # The date line stays last; Jinja placeholders are intact.
    assert prompt.endswith("{{ now().strftime('%A, %B %d, %Y') }}.")
    assert "{{ ha_name }}" in prompt


def test_reasoning_effort_is_low_for_mistral_5_only() -> None:
    for model in ("mistral-5-nano", "mistral-5-flash", "mistral-5-0-nano"):
        assert C.reasoning_effort(model) == "low"
    for model in ("ministral-8b-latest", "mistral-small-latest", "mistral-large-latest"):
        assert C.reasoning_effort(model) is None


def test_mistral_5_takes_no_temperature() -> None:
    for model in ("mistral-5-nano", "mistral-5-flash", "mistral-5-0-nano"):
        assert not C.supports_temperature(model)
    for model in ("ministral-8b-latest", "mistral-small-latest", "mistral-large-latest"):
        assert C.supports_temperature(model)

"""The single page starts without an exception with a hosted provider configured, with only a local Ollama, and with
nothing (then the visitor is asked for their own Groq key)."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

import utils

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")
KEYS = ["GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: None)


def run():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_the_page_loads_with_hosted_providers_and_has_no_model_to_choose(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    at = run()
    assert at.chat_input and at.session_state["SELECTED_LLM"] == "groq,gemini"
    assert not at.sidebar.radio and not at.sidebar.selectbox and not at.sidebar.text_input[0].label == "Groq API Key"
    assert [t.label for t in at.sidebar.toggle] == ["Search the web"]
    assert at.chat_message[0].markdown[0].value == "How can I help you?"


def test_the_page_loads_with_only_a_local_ollama(monkeypatch):
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: {"llama3.2:3b", "qwen2.5:7b"})
    at = run()
    assert at.chat_input and at.session_state["SELECTED_LLM"] == "ollama"
    assert at.session_state["SELECTED_GROQ_MODEL"] == "llama3.2:3b"


def test_the_page_asks_for_a_groq_key_when_nothing_is_configured():
    at = run()
    assert any("Groq API key" in e.value for e in at.info), "without any provider the Groq key is requested"
    assert at.sidebar.text_input[0].label == "Groq API Key"


def test_local_provider_uses_the_first_supported_model_pulled_and_the_ollama_host(monkeypatch):
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: {"mistral:7b", "qwen2.5:7b", "llama3.1:8b"})
    monkeypatch.setenv("OLLAMA_HOST", "ollama:11434")
    provider = utils.local_provider()
    assert provider["model"] == "llama3.1:8b" and provider["key"] is None
    assert provider["url"] == "http://ollama:11434/v1/chat/completions"
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: {"mistral:7b"})
    assert utils.local_provider() is None
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: None)
    assert utils.local_provider() is None


def test_settings_come_from_the_environment_or_streamlit_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    assert utils.setting("GROQ_API_KEY") == "from-env"
    monkeypatch.delenv("GROQ_API_KEY")
    assert utils.setting("GROQ_API_KEY") is None  # no secrets file in the tests
    monkeypatch.setattr(utils.st, "secrets", {"GROQ_API_KEY": "from-secrets"})
    assert utils.setting("GROQ_API_KEY") == "from-secrets"

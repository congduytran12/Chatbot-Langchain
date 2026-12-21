"""Smoke test: every page starts without an exception, with a hosted provider configured, with only a local Ollama,
and with nothing (then the visitor is asked for their own Groq key)."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

import utils

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ["app.py", "pages/basic_chatbot.py", "pages/context_aware_chatbot.py", "pages/chatbot_with_internet_access.py",
         "pages/chat_with_your_documents.py", "pages/chat_with_website.py"]
CHAT_PAGES = [p for p in PAGES if p.startswith("pages/") and "documents" not in p and "website" not in p]
KEYS = ["GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: None)


def run(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_loads_with_a_hosted_provider_and_has_nothing_to_choose(monkeypatch, page):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    at = run(page)
    assert not at.sidebar.radio and not at.sidebar.selectbox, "no model picker"
    assert not at.sidebar.text_input, "no key box"
    if page in CHAT_PAGES:
        assert at.chat_input, "chat box should be present"
        assert at.session_state["SELECTED_LLM"] == "groq,gemini"


@pytest.mark.parametrize("page", CHAT_PAGES)
def test_page_loads_with_only_a_local_ollama(monkeypatch, page):
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: {"llama3.2:3b", "qwen2.5:7b"})
    at = run(page)
    assert at.chat_input and at.session_state["SELECTED_LLM"] == "ollama"
    assert at.session_state["SELECTED_GROQ_MODEL"] == "llama3.2:3b"
    assert not at.sidebar.radio and not at.sidebar.selectbox


@pytest.mark.parametrize("page", [p for p in PAGES if p.startswith("pages/")])
def test_page_asks_for_a_groq_key_when_nothing_is_configured(page):
    at = run(page)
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

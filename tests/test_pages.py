"""Smoke test: every page starts without an exception, with and without Ollama running."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

import utils

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ["app.py", "pages/basic_chatbot.py", "pages/context_aware_chatbot.py", "pages/chatbot_with_internet_access.py",
         "pages/chat_with_your_documents.py", "pages/chat_with_website.py"]


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("ollama_running", [True, False])
def test_page_loads(monkeypatch, page, ollama_running):
    monkeypatch.setattr(utils, "installed_ollama_models",
                        lambda: {"llama3.2:3b", "qwen2.5:7b"} if ollama_running else None)
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, at.exception
    if ollama_running and page.startswith("pages/") and "documents" not in page and "website" not in page:
        assert at.chat_input, "chat box should be present"
    if not ollama_running and page.startswith("pages/"):
        assert any("Groq API key" in e.value for e in at.error), "without Ollama the Groq key is requested"


def test_ollama_models_in_radio_come_from_what_is_installed(monkeypatch):
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: {"qwen2.5:7b", "mistral:7b"})
    at = AppTest.from_file(str(ROOT / "pages/basic_chatbot.py"), default_timeout=60).run()
    assert at.sidebar.radio[0].options == ["Qwen 2.5 (7B)", utils.GROQ_LABEL]

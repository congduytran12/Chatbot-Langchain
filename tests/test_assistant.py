"""The single chat page: what is gathered from the sources, the prompt the model gets, and the page itself with a
fake provider server (no keys, no network)."""
import pathlib

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

import assistant
import providers
import utils
from test_providers import Fake, answer

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")


class Recorder(FakeListChatModel):
    seen: list = []

    def _call(self, messages, *args, **kwargs):
        self.seen.append(" ".join(str(m.content) for m in messages))
        return super()._call(messages, *args, **kwargs)


def store():
    docs = [Document(page_content="The Harbor Cafe opens at 7:45 am. " * 40, metadata={"source": "/tmp/x/cafe.pdf", "page": 2}),
            Document(page_content="Streamlit apps run on Community Cloud. " * 40, metadata={"source": "https://example.com/docs"})]
    return assistant.build_knowledge(docs, DeterministicFakeEmbedding(size=16))


def test_nothing_is_gathered_without_sources():
    assert assistant.gather(FakeListChatModel(responses=["x"]), [], "hi") == ([], [])
    assert assistant.build_knowledge([], DeterministicFakeEmbedding(size=16)) is None


def test_passages_name_the_file_and_page_or_the_website():
    found = assistant.search_knowledge(store(), "When does the cafe open?")
    labels = {p["label"] for p in found}
    assert labels == {"cafe.pdf, page 3", "https://example.com/docs"}
    assert {p["kind"] for p in found} == {"document", "website"}
    assert all(len(p["text"]) <= assistant.PASSAGE_CHARS for p in found)


def test_the_prompt_numbers_the_sources_and_keeps_the_conversation():
    passages = [assistant.passage("cafe.pdf, page 1", "Opens at 7:45.", "document"),
                assistant.passage("Title (https://a.b)", "Other text", "web")]
    history = [HumanMessage("hi"), AIMessage("hello")]
    messages = assistant.build_messages(history, "When does it open?", passages)
    assert messages[0].type == "system" and "[1] cafe.pdf, page 1\nOpens at 7:45." in messages[0].content
    assert "[2] Title (https://a.b)" in messages[0].content
    assert [m.content for m in messages[1:]] == ["hi", "hello", "When does it open?"]
    assert "numbered sources" not in assistant.build_messages([], "x", [])[0].content


def test_history_sent_to_the_model_is_trimmed():
    history = [HumanMessage(str(i)) for i in range(100)]
    messages = assistant.build_messages(history, "q", [])
    assert len(messages) == 1 + assistant.MAX_HISTORY + 1 and messages[1].content == "80"


def test_a_follow_up_is_rewritten_into_a_standalone_query():
    llm = Recorder(responses=['"price of the Harbor Cafe coffee"'], seen=[])
    history = [HumanMessage("Tell me about the Harbor Cafe"), AIMessage("It is a cafe.")]
    assert assistant.standalone_question(llm, history, "and the coffee price?") == "price of the Harbor Cafe coffee"
    assert "Harbor Cafe" in llm.seen[0] and "and the coffee price?" in llm.seen[0]
    assert assistant.standalone_question(llm, [], "first question") == "first question"  # nothing to rewrite


def test_a_model_that_fails_the_rewrite_leaves_the_question_alone():
    class Broken(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise RuntimeError("down")

    assert assistant.standalone_question(Broken(responses=["x"]), [HumanMessage("a")], "q?") == "q?"


def test_gather_uses_the_knowledge_and_the_web_and_reports_a_failed_search(monkeypatch):
    llm = FakeListChatModel(responses=["unused"])
    monkeypatch.setattr(assistant, "web_search", lambda query: [assistant.passage("Web page (https://w)", "web text", "web")])
    passages, notes = assistant.gather(llm, [], "Harbor Cafe hours?", store(), use_web=True)
    assert {p["kind"] for p in passages} == {"document", "website", "web"} and notes == []

    def broken(query):
        raise ConnectionError("blocked")

    monkeypatch.setattr(assistant, "web_search", broken)
    passages, notes = assistant.gather(llm, [], "Harbor Cafe hours?", None, use_web=True)
    assert passages == [] and "web search failed" in notes[0]
    monkeypatch.setattr(assistant, "web_search", lambda query: [])
    assert assistant.gather(llm, [], "x", None, use_web=True)[1] == ["The web search found nothing."]


def test_web_label_is_short():
    long = assistant.web_label("word " * 30, "https://news.site.com/a")
    assert long.endswith("… (news.site.com)") and len(long) < 90
    assert assistant.web_label("", "https://a.com/x") == "a.com"
    assert assistant.web_label("Only title", "") == "Only title"


def test_web_search_turns_results_into_passages(monkeypatch):
    import ddgs

    calls = []

    class FakeDDGS:
        def text(self, query, max_results, backend="auto"):
            calls.append(backend)
            assert query == "q" and max_results == assistant.WEB_RESULTS
            if backend == "brave":
                raise RuntimeError("blocked")
            if backend == "auto":
                return [{"title": "T", "href": "https://www.t.com/a?x=1", "body": "body"},
                        {"title": "empty", "href": "https://e", "body": ""}]
            return []

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    # each general engine is asked in turn (one failing, others empty), then any engine
    assert assistant.web_search("q") == [{"label": "T (t.com)", "text": "body", "kind": "web"}]
    assert calls == list(assistant.WEB_BACKENDS) + ["auto"]


# ---- the page itself ------------------------------------------------------------------------------------------

@pytest.fixture
def page(monkeypatch):
    server = Fake()
    providers.paused_until.clear()
    base = "http://127.0.0.1:%d" % server.server.server_port
    monkeypatch.setenv("GROQ_API_KEY", "q")
    monkeypatch.setenv("GROQ_API_URL", base + "/groq")
    for name in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(utils, "installed_ollama_models", lambda: None)
    yield server
    server.server.shutdown()
    providers.paused_until.clear()


def last_reply(at):
    return at.chat_message[-1].markdown[0].value


def test_the_page_answers_and_remembers_the_conversation(page):
    page.plan = {"/groq": lambda body: (200, {}, ["Hello ", "Duy."] if len(body["messages"]) == 2 else ["Your name is Duy."])}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("I am Duy").run()
    assert not at.exception, at.exception
    assert last_reply(at) == "Hello Duy."
    at.chat_input[0].set_value("Who am I?").run()
    assert last_reply(at) == "Your name is Duy."
    sent = page.seen[-1][2]["messages"]
    assert [m["content"] for m in sent[1:]] == ["I am Duy", "Hello Duy.", "Who am I?"]


def test_new_conversation_forgets_everything(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hi").run()
    assert len(at.session_state["messages"]) == 2
    next(b for b in at.sidebar.button if b.label == "New conversation").click().run()
    assert at.session_state["messages"] == [] and at.session_state["_history_chat"] == []


def test_web_search_toggle_puts_numbered_sources_in_the_prompt_and_under_the_answer(page, monkeypatch):
    page.plan = {"/groq": answer("Paris [1].")}
    monkeypatch.setattr(assistant, "web_search",
                        lambda query: [assistant.passage("France (https://f)", "Paris is the capital of France.", "web")])
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.toggle[0].set_value(True).run()
    at.chat_input[0].set_value("Capital of France?").run()
    assert not at.exception, at.exception
    system = page.seen[-1][2]["messages"][0]["content"]
    assert "[1] France (https://f)\nParis is the capital of France." in system
    assert at.session_state["messages"][-1]["sources"][0]["label"] == "France (https://f)"


def test_websites_are_read_once_and_searched(page, monkeypatch):
    page.plan = {"/groq": answer("It runs on Community Cloud [1].")}
    reads = []
    monkeypatch.setattr(utils, "scrape_website", lambda url: reads.append(url) or "Streamlit apps run on Community Cloud. " * 30)
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].set_value("https://example.com/docs").run()
    next(b for b in at.sidebar.button if "Add website" in b.label).click().run()
    at.chat_input[0].set_value("Where do apps run?").run()
    at.chat_input[0].set_value("And how long?").run()
    assert not at.exception, at.exception
    assert reads == ["https://example.com/docs"]  # not read again for the second question
    assert "[1] https://example.com/docs" in page.seen[-1][2]["messages"][0]["content"]


def test_an_invalid_address_and_an_unreadable_site_are_reported(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    monkeypatch.setattr(utils, "scrape_website", lambda url: "")
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].set_value("not a url").run()
    next(b for b in at.sidebar.button if "Add website" in b.label).click().run()
    assert any("Invalid URL" in e.value for e in at.sidebar.error)
    at.sidebar.text_input[0].set_value("https://down.example").run()
    next(b for b in at.sidebar.button if "Add website" in b.label).click().run()
    assert any("Could not read https://down.example" in e.value for e in at.sidebar.error)
    at.chat_input[0].set_value("hi").run()
    assert not at.exception and last_reply(at) == "ok"  # the chat still works without sources


def test_when_no_provider_answers_the_page_says_so_and_keeps_no_trace(page):
    page.plan = {"/groq": lambda body: (500, {}, [])}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hi").run()
    assert not at.exception, at.exception
    assert any("No model could answer" in e.value for e in at.error)
    assert at.session_state["messages"] == [] and at.session_state["_history_chat"] == []


def test_transcript_lists_questions_answers_provider_and_sources():
    messages = [
        {"role": "user", "content": "What is X?"},
        {"role": "assistant", "content": "X is Y [1].", "by": "groq", "sources": [{"label": "Page (site.com)", "text": "t"}]},
        {"role": "user", "content": "And Z?"},
        {"role": "assistant", "content": "Z."},
    ]
    text = assistant.transcript(messages)
    assert text.startswith("# Conversation")
    assert "**You:** What is X?" in text and "**Assistant:** X is Y [1]." in text
    assert "*Answered by groq*" in text and "- [1] Page (site.com)" in text
    assert text.index("What is X?") < text.index("And Z?") < text.index("**Assistant:** Z.")
    assert "Answered by" not in text.split("And Z?")[1]


def test_transcript_of_nothing_is_just_the_heading():
    assert assistant.transcript([]) == "# Conversation\n"

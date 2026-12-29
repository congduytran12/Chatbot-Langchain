"""The single chat page: what is gathered from the sources, the prompt the model gets, and the page itself with a
fake provider server (no keys, no network)."""
import io
import logging
import pathlib

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pypdf import PdfWriter
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

import assistant
import providers
import utils
from streaming import StreamHandler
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


def test_the_system_prompt_says_what_the_app_can_do():
    system = assistant.build_messages([], "x", [])[0].content
    for word in ("sidebar", "web search", "PDF", "websites", "language"):
        assert word in system
    assert assistant.SOURCES_NOTE.strip() not in system  # the note about the passages comes only with passages
    with_passages = assistant.build_messages([], "x", [assistant.passage("a", "b", "web")])[0].content
    assert with_passages.startswith(assistant.SYSTEM) and assistant.SOURCES_NOTE.strip() in with_passages


def test_the_prompt_ties_the_reply_language_to_the_latest_message_whatever_the_sources_say():
    """A model answered "What can you do?" in Spanish: the reply language is pinned to the latest message, for the
    conversation, the passages and the instructions themselves (a model cannot be tested here, only what it is told)."""
    system = assistant.build_messages([], "What can you do?", [])[0].content
    assert "in the language of the user's latest message" in system
    assert "even when earlier messages, the passages or these instructions are in another language" in system
    assert "too short to tell" in system and "or English when there is none" in system  # a fallback for "ok" or "42"
    with_passages = assistant.build_messages([], "x", [assistant.passage("a", "b", "web")])[0].content
    note = with_passages.split(assistant.SYSTEM, 1)[1]
    assert "may be in another language than the question" in note and "answer in the language of the question" in note
    # the language rule sits in the part every question gets, ahead of the passages
    assert with_passages.index("latest message") < with_passages.index("[1] a")


def test_sources_are_described_with_counts():
    assert assistant.describe_sources(False, 0, 0) == []
    assert assistant.describe_sources(True, 1, 2) == ["Web search", "1 PDF", "2 websites"]
    assert assistant.describe_sources(False, 3, 1) == ["3 PDFs", "1 website"]


def test_example_questions_start_with_the_sources_that_are_on_and_are_never_more_than_four():
    assert assistant.example_prompts() == list(assistant.EXAMPLES)[:4]
    assert "PDFs" in assistant.example_prompts(files=2)[0] and assistant.example_prompts(files=2)[1:] == list(assistant.EXAMPLES)[:3]
    assert "websites" in assistant.example_prompts(websites=1)[0]
    assert "news" in assistant.example_prompts(use_web=True)[0]
    everything = assistant.example_prompts(True, 1, 1)
    assert len(everything) == 4 and len(set(everything)) == 4
    assert [("PDFs" in q, "websites" in q, "news" in q) for q in everything[:3]] == [(True, False, False), (False, True, False), (False, False, True)]
    assert all(q.strip() for q in assistant.EXAMPLES) and len(set(assistant.EXAMPLES)) == len(assistant.EXAMPLES)


def test_ratings_go_into_the_transcript():
    messages = [
        {"role": "user", "content": "A?"},
        {"role": "assistant", "content": "a", "by": "groq", "feedback": 1},
        {"role": "user", "content": "B?"},
        {"role": "assistant", "content": "b", "feedback": 0},
        {"role": "user", "content": "C?"},
        {"role": "assistant", "content": "c", "feedback": None},
    ]
    parts = assistant.transcript(messages).split("**You:**")
    assert "*Answered by groq* · *You rated it helpful*" in parts[1]
    assert "*You rated it not helpful*" in parts[2] and "Answered by" not in parts[2]
    assert "rated" not in parts[3]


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


def add_website(at, url):
    """Type an address in the sidebar box and press "Add website". The box is in a form, so its text only counts when
    the button is pressed (or Enter): there is no run in between."""
    at.sidebar.text_input[0].set_value(url)
    next(b for b in at.sidebar.button if "Add website" in b.label).click().run()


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
    add_website(at, "https://example.com/docs")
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
    add_website(at, "not a url")
    assert any("Invalid URL" in e.value for e in at.sidebar.error)
    add_website(at, "https://down.example")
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


# ---- example questions, the line of sources and the ratings ---------------------------------------------------------

def blank_pdf():
    """A PDF with a page and no text, like a scan."""
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    return buffer.getvalue()


def badge_line(at):
    """The badges of the line under the title (without its "Sources on:"), or None when no source is on."""
    line = next((c.value for c in at.main.caption if c.value.startswith("Sources on: ")), None)
    return line and line.removeprefix("Sources on: ")


@pytest.fixture
def log_lines():
    """What the app writes to its log (Streamlit's loggers do not propagate, so the log capture fixture misses them)."""
    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler, level = Collect(logging.INFO), utils.logger.level
    utils.logger.addHandler(handler)
    utils.logger.setLevel(logging.INFO)
    yield lines
    utils.logger.removeHandler(handler)
    utils.logger.setLevel(level)


def test_an_empty_page_offers_examples_and_a_click_asks_that_question(page):
    page.plan = {"/groq": answer("RAG is search plus generation.")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert [b.label for b in at.main.button] == list(assistant.EXAMPLES)
    assert at.chat_message[0].markdown[0].value == "How can I help you?"
    example = at.main.button[1].label
    at.main.button[1].click().run()
    assert not at.exception, at.exception
    assert [m["content"] for m in at.session_state["messages"]] == [example, "RAG is search plus generation."]
    assert page.seen[-1][2]["messages"][-1]["content"] == example  # the model got it as an ordinary question
    assert at.chat_message[0].markdown[0].value == example and last_reply(at) == "RAG is search plus generation."
    assert not at.main.button  # the examples are only for an empty page
    at.run()
    assert not at.main.button and len(at.session_state["messages"]) == 2  # a rerun does not ask it again


def test_typing_a_question_hides_the_examples_and_new_conversation_brings_them_back(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hi").run()
    assert not at.main.button
    next(b for b in at.sidebar.button if b.label == "New conversation").click().run()
    assert [b.label for b in at.main.button] == list(assistant.EXAMPLES)


def test_the_examples_follow_the_sources_that_are_on(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.toggle[0].set_value(True).run()
    labels = [b.label for b in at.main.button]
    assert "news" in labels[0] and labels[1:] == list(assistant.EXAMPLES)[:3]


def test_the_page_says_which_sources_are_on(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    monkeypatch.setattr(utils, "scrape_website", lambda url: "Streamlit apps run on Community Cloud. " * 30)
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert badge_line(at) is None and any("No sources are on" in c.value for c in at.main.caption)
    at.sidebar.toggle[0].set_value(True).run()
    assert badge_line(at) == ":blue-badge[Web search]"
    add_website(at, "https://example.com/docs")
    assert badge_line(at) == ":blue-badge[Web search] :blue-badge[1 website]"
    at.sidebar.toggle[0].set_value(False).run()
    assert badge_line(at) == ":blue-badge[1 website]" and not any("No sources" in c.value for c in at.main.caption)


def test_a_readable_pdf_is_counted_and_the_example_asks_about_it(page, monkeypatch):
    page.plan = {"/groq": answer("It opens at 7:45 [1].")}
    pages = [Document(page_content="The Harbor Cafe opens at 7:45 am. " * 40, metadata={"source": "/tmp/x/cafe.pdf", "page": 0})]
    monkeypatch.setattr(utils, "load_pdf_documents", lambda files: pages)
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("cafe.pdf", b"%PDF", "application/pdf").run()
    assert not at.exception, at.exception
    assert badge_line(at) == ":blue-badge[1 PDF]" and not at.sidebar.error
    assert at.main.button[0].label == "Summarize the uploaded PDFs in five bullet points."
    at.main.button[0].click().run()
    assert "[1] cafe.pdf, page 1" in page.seen[-1][2]["messages"][0]["content"]
    assert at.session_state["messages"][-1]["sources"][0]["label"] == "cafe.pdf, page 1"


def test_sources_that_cannot_be_read_are_reported_and_not_counted(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    monkeypatch.setattr(utils, "scrape_website", lambda url: "")
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("scan.pdf", blank_pdf(), "application/pdf").run()
    assert not at.exception, at.exception
    assert [e.value for e in at.sidebar.error] == ["No text found in scan.pdf (scanned PDFs are not supported)"]
    add_website(at, "https://down.example")
    assert {e.value for e in at.sidebar.error} == {"No text found in scan.pdf (scanned PDFs are not supported)",
                                                   "Could not read https://down.example"}
    assert badge_line(at) is None and any("No sources are on" in c.value for c in at.main.caption)
    assert "PDFs" not in at.main.button[0].label  # nothing readable, so no question about the files
    at.chat_input[0].set_value("hi").run()
    assert not at.exception and last_reply(at) == "ok"


def text_pages(content, name="x.pdf"):
    return [Document(page_content=content * 40, metadata={"source": "/tmp/x/" + name, "page": 0})]


def test_pdfs_with_the_same_name_are_judged_one_by_one(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    monkeypatch.setattr(utils, "load_pdf_documents",
                        lambda files: text_pages("The Harbor Cafe opens at 7:45 am. ") if files[0].getvalue() == b"text" else text_pages(""))
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("same.pdf", b"text", "application/pdf").upload("same.pdf", b"scan", "application/pdf").run()
    assert not at.exception, at.exception
    assert [e.value for e in at.sidebar.error] == ["No text found in same.pdf (scanned PDFs are not supported)"]
    assert badge_line(at) == ":blue-badge[1 PDF]"  # the readable one still counts


def test_a_pdf_replaced_by_one_with_the_same_name_and_size_is_read_again(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    read = []

    def load(files):
        read.append(files[0].getvalue())
        return text_pages(files[0].getvalue().decode() + " ", "menu.pdf")

    monkeypatch.setattr(utils, "load_pdf_documents", load)
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("menu.pdf", b"soup of the day", "application/pdf").run()
    at.sidebar.file_uploader[0].clear().upload("menu.pdf", b"fish of the day", "application/pdf").run()
    assert not at.exception, at.exception
    assert read == [b"soup of the day", b"fish of the day"]  # same name, same size, other content


def test_a_website_that_was_down_can_be_read_again_with_one_click(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    site = {"up": False}
    monkeypatch.setattr(utils, "scrape_website", lambda url: "Streamlit apps run on Community Cloud. " * 30 if site["up"] else "")
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    add_website(at, "https://flaky.example")
    assert [e.value for e in at.sidebar.error] == ["Could not read https://flaky.example"] and badge_line(at) is None
    site["up"] = True
    next(b for b in at.sidebar.button if b.label == "Read the sources again").click().run()
    assert not at.exception, at.exception
    assert not at.sidebar.error and badge_line(at) == ":blue-badge[1 website]"
    assert not [b for b in at.sidebar.button if b.label == "Read the sources again"]  # nothing left to retry


def test_a_scanned_pdf_is_not_offered_for_a_retry(page, monkeypatch):
    page.plan = {"/groq": answer("ok")}
    monkeypatch.setattr(utils, "configure_embedding_model", lambda: DeterministicFakeEmbedding(size=16))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("scan.pdf", blank_pdf(), "application/pdf").run()
    assert at.sidebar.error and not [b for b in at.sidebar.button if b.label == "Read the sources again"]  # it would fail again


def test_a_session_kept_open_from_the_previous_version_does_not_crash_the_page(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["_kb_key"] = ((), ())  # no sources, as the previous version recorded it
    at.session_state["_kb_failed"] = ["old.pdf"]  # the previous version kept a list of names under this key
    at.run()
    assert not at.exception, at.exception
    at.chat_input[0].set_value("hi").run()
    assert not at.exception and last_reply(at) == "ok"


def test_an_answer_can_be_rated_and_the_rating_is_kept_logged_and_downloadable(page, log_lines):
    page.plan = {"/groq": answer("Paris.")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.feedback  # nothing to rate yet
    at.chat_input[0].set_value("Capital   of France?").run()
    assert len(at.feedback) == 1 and at.feedback[0].value is None  # there in the run that wrote the answer
    at.feedback[0].set_value(1).run()
    assert not at.exception, at.exception
    assert at.session_state["messages"][1]["feedback"] == 1 and at.feedback[0].value == 1
    assert any(line.startswith("Feedback: helpful (answered by groq") and line.endswith("for: Capital of France?")
               for line in log_lines), log_lines
    assert "*You rated it helpful*" in assistant.transcript(at.session_state["messages"])
    at.chat_input[0].set_value("And Germany?").run()
    assert [f.value for f in at.feedback] == [1, None]  # the first rating stays, the new answer is not rated
    at.feedback[1].set_value(0).run()
    at.feedback[0].set_value(None).run()  # taking a thumb back removes the rating
    assert [m.get("feedback") for m in at.session_state["messages"] if m["role"] == "assistant"] == [None, 0]
    assert [line for line in log_lines if line.startswith("Feedback:")][-1].startswith("Feedback: not helpful")


def test_ratings_do_not_survive_a_new_conversation_or_a_failed_answer(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hi").run()
    at.feedback[0].set_value(1).run()
    next(b for b in at.sidebar.button if b.label == "New conversation").click().run()
    assert not at.feedback and not [k for k in at.session_state if str(k).startswith("feedback_")]
    at.chat_input[0].set_value("hello again").run()
    assert [f.value for f in at.feedback] == [None]  # a new answer starts without the old thumb
    page.plan = {"/groq": lambda body: (500, {}, [])}
    at.chat_input[0].set_value("broken").run()
    assert len(at.feedback) == 1 and any("No model could answer" in e.value for e in at.error)


# ---- stopping an answer, and adding a website with Enter ------------------------------------------------------

class Box:
    """Stands in for the place on the page where the answer is drawn."""

    def __init__(self):
        self.drawn = []

    def markdown(self, text):
        self.drawn.append(text)


def test_the_stream_handler_keeps_the_text_on_screen_and_the_provider_for_a_stopped_answer():
    box, pending = Box(), {"partial": "", "by": ""}
    handler = StreamHandler(box, pending=pending, by=lambda: "groq")
    handler.on_llm_new_token("<think>Let me")
    assert pending["partial"] == "" and box.drawn[-1] == "_Thinking..._"  # the reasoning is neither shown nor kept
    handler.on_llm_new_token(" see</think>Pa")
    handler.on_llm_new_token("ris")
    assert pending == {"partial": "Paris", "by": "groq"} and box.drawn[-1] == "Paris"
    plain = StreamHandler(Box())  # without a pending dict it only draws, as before
    plain.on_llm_new_token("Hi")
    assert plain.pending is None and plain.container.drawn == ["Hi"]


def test_the_text_is_kept_before_it_is_drawn_because_a_stop_interrupts_the_drawing():
    class Interrupted(BaseException):  # what Streamlit raises inside the drawing call when a rerun is asked for
        pass

    class Breaking(Box):
        def markdown(self, text):
            raise Interrupted

    pending = {"partial": ""}
    with pytest.raises(Interrupted):
        StreamHandler(Breaking(), pending=pending).on_llm_new_token("Paris is")
    assert pending["partial"] == "Paris is"


def stopped_state(at, partial="Paris is the capi", sources=()):
    """What a run leaves behind when it is stopped while its answer is written: the question, and the text so far."""
    at.session_state["messages"] = [{"role": "user", "content": "Tell me about Paris"}]
    at.session_state["_pending"] = {"question": "Tell me about Paris", "partial": partial, "by": "groq",
                                    "sources": list(sources)}


def test_a_stopped_answer_stays_in_the_chat_marked_as_stopped(page):
    page.plan = {"/groq": answer("ok")}
    source = assistant.passage("France (https://f)", "Paris is the capital of France.", "web")
    at = AppTest.from_file(APP, default_timeout=60)
    stopped_state(at, sources=[source])
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["messages"][-1] == {"role": "assistant", "content": "Paris is the capi", "sources": [source],
                                                "by": "groq", "stopped": True}
    assert "_pending" not in at.session_state
    assert last_reply(at) == "Paris is the capi"
    captions = [c.value for c in at.chat_message[-1].caption]
    assert "Stopped before the end." in captions and "Answered by groq" in captions
    assert [type(m).__name__ for m in at.session_state["_history_chat"]] == ["HumanMessage", "AIMessage"]
    assert at.session_state["_history_chat"][1].content == "Paris is the capi"
    assert page.seen == []  # settling a stopped answer asks no model


def test_the_download_of_the_chat_says_which_answer_was_stopped():
    messages = [{"role": "user", "content": "A?"}, {"role": "assistant", "content": "a", "by": "groq", "stopped": True},
                {"role": "user", "content": "B?"}, {"role": "assistant", "content": "b"}]
    parts = assistant.transcript(messages).split("**You:**")
    assert "*Stopped before the end* · *Answered by groq*" in parts[1]
    assert "Stopped" not in parts[2]


@pytest.mark.parametrize("partial", ["", "  \n"])
def test_a_question_stopped_before_any_text_is_taken_back(page, partial):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60)
    stopped_state(at, partial=partial)
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["messages"] == [] and at.session_state["_history_chat"] == []
    assert "_pending" not in at.session_state
    assert at.chat_message[0].markdown[0].value == "How can I help you?"  # as for a new conversation


def test_a_new_question_typed_while_an_answer_is_written_keeps_what_was_written(page):
    page.plan = {"/groq": answer("London is on the Thames.")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    stopped_state(at)
    at.chat_input[0].set_value("And London?").run()
    assert not at.exception, at.exception
    assert [(m["role"], m["content"], m.get("stopped")) for m in at.session_state["messages"]] == [
        ("user", "Tell me about Paris", None), ("assistant", "Paris is the capi", True),
        ("user", "And London?", None), ("assistant", "London is on the Thames.", None)]
    sent = page.seen[-1][2]["messages"]
    assert [m["content"] for m in sent[1:]] == ["Tell me about Paris", "Paris is the capi", "And London?"]


def test_a_leftover_that_does_not_belong_to_the_conversation_is_dropped(page):
    page.plan = {"/groq": answer("ok")}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.session_state["_pending"] = {"question": "Gone", "partial": "text", "by": "", "sources": []}
    at.run()  # the conversation was reset meanwhile: there is no such question to answer
    assert not at.exception, at.exception
    assert at.session_state["messages"] == [] and "_pending" not in at.session_state


def test_the_stop_button_is_there_while_an_answer_is_written_and_gone_when_it_is_done(page, monkeypatch):
    events, real_button = [], DeltaGenerator.button

    def spy(self, label, *args, **kwargs):
        if "Stop" in label:
            events.append("stop button")
        return real_button(self, label, *args, **kwargs)

    def plan(body):
        events.append("model asked")
        return 200, {}, ["Hel", "lo."]

    monkeypatch.setattr(DeltaGenerator, "button", spy)
    page.plan = {"/groq": plan}
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert events == []  # no button before a question
    at.chat_input[0].set_value("hi").run()
    assert not at.exception, at.exception
    assert events == ["stop button", "model asked"]  # on the page before the model is asked
    assert not [b for b in at.button if "Stop" in b.label]  # and taken away with the answer
    assert "_pending" not in at.session_state and "stopped" not in at.session_state["messages"][-1]
    assert last_reply(at) == "Hello."


def test_a_failed_answer_leaves_no_stop_button_and_nothing_pending(page):
    page.plan = {"/groq": lambda body: (500, {}, [])}
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hi").run()
    assert at.error and not at.exception
    assert not [b for b in at.button if "Stop" in b.label]
    assert "_pending" not in at.session_state and at.session_state["messages"] == []


def test_the_website_box_and_its_button_are_one_form_so_that_enter_adds_the_website(page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    box = at.sidebar.text_input[0]
    button = next(b for b in at.sidebar.button if "Add website" in b.label)
    assert box.label == "Add a website" and box.placeholder == "https://"
    assert box.proto.form_id == button.proto.form_id == "add_website"
    assert not any(b.proto.form_id == "add_website" for b in at.sidebar.button if "Add website" not in b.label)


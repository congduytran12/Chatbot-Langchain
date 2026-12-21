"""The failover chat model against a local fake server that speaks the OpenAI streaming format (no keys, no network)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import Tool

import providers
from prompts import REACT_CHAT_PROMPT


class Fake:
    """A fake provider server: `plan` maps a path to a function(request body) -> (status, headers, text pieces)."""

    def __init__(self):
        self.plan = {}
        self.seen = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.seen.append((self.path, self.headers.get("Authorization"), body))
                status, headers, pieces = fake.plan[self.path](body)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                if status != 200:
                    self.end_headers()
                    return
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in pieces:
                    event = {"choices": [{"delta": {"content": piece}}]}
                    self.wfile.write(("data: %s\n\n" % json.dumps(event)).encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def provider(self, name, path, key="k-" + "x"):
        return {"name": name, "key": key, "model": name + "-model", "extra": {},
                "url": "http://127.0.0.1:%d%s" % (self.server.server_port, path)}

    def paths(self):
        return [path for path, _, _ in self.seen]


@pytest.fixture
def fake():
    server = Fake()
    providers.paused_until.clear()
    yield server
    server.server.shutdown()
    providers.paused_until.clear()


def answer(*pieces):
    return lambda body: (200, {}, list(pieces))


def failing(status, **headers):
    return lambda body: (status, headers, [])


def chat(fake, *names):
    return providers.FailoverChat(providers=[fake.provider(n, "/" + n) for n in names])


def test_the_first_provider_answers_and_the_others_are_not_asked(fake):
    fake.plan = {"/a": answer("Hel", "lo"), "/b": answer("unused")}
    assert chat(fake, "a", "b").invoke("hi").content == "Hello"
    assert fake.paths() == ["/a"]


def test_request_uses_the_openai_format_with_the_key_the_model_and_the_roles(fake):
    fake.plan = {"/a": answer("ok")}
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    chat(fake, "a").invoke([SystemMessage("be brief"), HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2")],
                           stop=["Observation"])
    _, auth, body = fake.seen[0]
    assert auth == "Bearer k-x" and body["model"] == "a-model" and body["stream"] is True
    assert [(m["role"], m["content"]) for m in body["messages"]] == [
        ("system", "be brief"), ("user", "q1"), ("assistant", "a1"), ("user", "q2")]
    assert body["stop"] == ["Observation"]


def test_a_429_moves_on_at_once_and_the_provider_rests_and_is_tried_last_afterwards(fake):
    fake.plan = {"/a": failing(429, **{"Retry-After": "30"}), "/b": answer("from b")}
    model = chat(fake, "a", "b")
    assert model.invoke("hi").content == "from b"
    assert fake.paths() == ["/a", "/b"]
    assert 20 < providers.paused_until["a"] - __import__("time").monotonic() <= 30
    fake.seen.clear()
    assert model.invoke("again").content == "from b"
    assert fake.paths() == ["/b"]  # a is resting, b is asked first


def test_a_resting_provider_is_still_the_last_resort(fake):
    fake.plan = {"/a": answer("from a"), "/b": failing(500)}
    providers.pause_provider("a", 60)
    assert chat(fake, "a", "b").invoke("hi").content == "from a"
    assert fake.paths() == ["/b", "/a"]


def test_errors_and_empty_answers_fall_through_to_the_next_provider(fake):
    fake.plan = {"/a": failing(500), "/b": answer(), "/c": answer("from c")}
    assert chat(fake, "a", "b", "c").invoke("hi").content == "from c"
    assert fake.paths() == ["/a", "/b", "/c"]


def test_an_unreachable_provider_is_skipped(fake):
    fake.plan = {"/b": answer("from b")}
    dead = {"name": "dead", "key": "k", "model": "m", "extra": {}, "url": "http://127.0.0.1:9/v1"}
    model = providers.FailoverChat(providers=[dead, fake.provider("b", "/b")])
    assert model.invoke("hi").content == "from b"


def test_when_none_answers_the_error_names_each_provider(fake):
    fake.plan = {"/a": failing(500), "/b": failing(429)}
    with pytest.raises(providers.ProviderError) as error:
        chat(fake, "a", "b").invoke("hi")
    assert "a failed" in str(error.value) and "b returned status 429" in str(error.value)


def test_nothing_configured_is_an_error():
    with pytest.raises(providers.ProviderError, match="No provider is configured"):
        providers.FailoverChat(providers=[]).invoke("hi")


def test_tokens_reach_a_streaming_callback_once_each(fake):
    fake.plan = {"/a": answer("One ", "two ", "three")}
    tokens = []

    class Handler(BaseCallbackHandler):
        def on_llm_new_token(self, token, **kwargs):
            tokens.append(token)

    chat(fake, "a").invoke("hi", {"callbacks": [Handler()]})
    assert tokens == ["One ", "two ", "three"]
    assert "".join(c.content for c in chat(fake, "a").stream("hi")) == "One two three"


def test_a_provider_that_breaks_half_way_is_an_error_not_a_second_answer(fake):
    def half(body):
        return 200, {}, ["partial"]

    fake.plan = {"/a": half, "/b": answer("from b")}
    model = chat(fake, "a", "b")
    original = providers._pieces

    def breaking(provider, response):
        yield from original(provider, response)
        if provider["name"] == "a":
            raise providers.ProviderError("connection lost")

    providers._pieces = breaking
    try:
        with pytest.raises(providers.ProviderError, match="stopped answering"):
            model.invoke("hi")
    finally:
        providers._pieces = original
    assert fake.paths() == ["/a"]


def test_configured_providers_follow_the_documented_order_and_overrides():
    env = {"GEMINI_API_KEY": "g", "GROQ_API_KEY": "q", "CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "acc",
           "OPENROUTER_API_KEY": "o", "GROQ_MODEL": "my-model"}
    found = providers.configured(env.get)
    assert [p["name"] for p in found] == ["groq", "openrouter", "gemini", "cloudflare"]
    assert found[0]["model"] == "my-model" and "accounts/acc/ai" in found[3]["url"]
    assert providers.configured({"CLOUDFLARE_API_TOKEN": "t"}.get) == []  # needs an account too
    assert providers.configured({}.get) == []


def test_retry_after_is_a_bounded_number_of_seconds():
    assert providers.retry_after_seconds("12") == 12
    assert providers.retry_after_seconds("99999") == providers.MAX_PAUSE
    assert providers.retry_after_seconds("Wed, 21 Oct 2026 07:28:00 GMT") == providers.RATE_LIMIT_PAUSE
    assert providers.retry_after_seconds(None) == providers.RATE_LIMIT_PAUSE


def test_works_inside_a_conversation_chain_with_memory(fake):
    fake.plan = {"/a": lambda body: (200, {}, ["Nice to meet you, ", "Duy."])}
    chain = ConversationChain(llm=chat(fake, "a"))
    assert chain.invoke({"input": "I am Duy"})["response"] == "Nice to meet you, Duy."
    chain.invoke({"input": "Who am I?"})
    last_prompt = fake.seen[-1][2]["messages"][-1]["content"]
    assert "I am Duy" in last_prompt and "Nice to meet you, Duy." in last_prompt


def test_the_react_agent_runs_its_tool_loop_and_stops_at_the_observation(fake):
    replies = iter(["Thought: Do I need to use a tool? Yes\nAction: Search\nAction Input: capital of France",
                    "Thought: Do I need to use a tool? No\nFinal Answer: Paris."])
    fake.plan = {"/a": lambda body: (200, {}, [next(replies)])}
    calls = []
    tool = Tool(name="Search", description="web search", func=lambda q: calls.append(q) or "Paris is the capital.")
    memory = ConversationBufferMemory(memory_key="chat_history")
    agent = create_react_agent(chat(fake, "a"), [tool], REACT_CHAT_PROMPT)
    result = AgentExecutor(agent=agent, tools=[tool], memory=memory).invoke(
        {"input": "Capital of France?", "chat_history": memory.chat_memory.messages})
    assert calls == ["capital of France"] and result["output"] == "Paris."
    assert fake.seen[0][2]["stop"] == ["\nObservation"]


def test_a_page_answers_through_the_providers_and_skips_one_that_is_rate_limited(fake, monkeypatch):
    """The real page, a question typed into it, a fake Groq that answers 429 and a fake Gemini that answers."""
    import pathlib

    from streamlit.testing.v1 import AppTest

    fake.plan = {"/groq": failing(429), "/gemini": answer("Xin chào, ", "mình là bot.")}
    base = "http://127.0.0.1:%d" % fake.server.server_port
    for name, value in {"GROQ_API_KEY": "q", "GROQ_API_URL": base + "/groq", "GEMINI_API_KEY": "g",
                        "GEMINI_API_URL": base + "/gemini"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("utils.installed_ollama_models", lambda: None)
    page = str(pathlib.Path(__file__).resolve().parent.parent / "pages" / "basic_chatbot.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    at.chat_input[0].set_value("Chào bạn").run()
    assert not at.exception, at.exception
    assert [m.markdown[0].value if m.markdown else None for m in at.chat_message][-1] == "Xin chào, mình là bot."
    assert fake.paths() == ["/groq", "/gemini"]
    assert fake.seen[-1][2]["model"] == "gemini-3.8-flash"

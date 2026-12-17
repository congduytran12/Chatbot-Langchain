import utils


def test_strip_think_removes_reasoning_block():
    text = "<think>The user wants a greeting.\nKeep it short.</think>\n\nHello!"
    assert utils.strip_think(text) == "Hello!"


def test_strip_think_hides_unfinished_block_while_streaming():
    assert utils.strip_think("<think>still reasoning...") == ""
    assert utils.strip_think("Answer part <think>half") == "Answer part"


def test_strip_think_leaves_normal_text_alone():
    assert utils.strip_think("Plain answer with <b>html</b>.") == "Plain answer with <b>html</b>."


def test_groq_filter_keeps_chat_models_and_puts_preferred_first():
    ids = ["whisper-large-v3", "llama-3.1-8b-instant", "openai/gpt-oss-120b", "canopylabs/orpheus-v1-english",
           "meta-llama/llama-prompt-guard-2-22m", "groq/compound", "qwen/qwen3.8-27b", "openai/gpt-oss-safeguard-20b",
           "llama-3.3-70b-versatile"]
    assert utils.filter_groq_chat_models(ids) == [
        "openai/gpt-oss-120b", "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant", "qwen/qwen3.8-27b"]


def test_supported_local_models_include_the_ones_in_the_readme():
    names = set(utils.OLLAMA_MODELS.values())
    assert {"llama3.2:3b", "qwen2.5:7b", "deepseek-r1:8b"} <= names


def test_fastembed_wrapper_is_lazy_and_returns_plain_lists(monkeypatch):
    import sys, types
    import numpy as np

    loaded = []

    class FakeTextEmbedding:
        def __init__(self, model_name):
            loaded.append(model_name)

        def embed(self, texts):
            return (np.array([float(len(t)), 1.0]) for t in texts)

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTextEmbedding))
    emb = utils.FastEmbedEmbeddings("some-model")
    assert loaded == []  # nothing loaded until needed
    assert emb.embed_documents(["ab", "abc"]) == [[2.0, 1.0], [3.0, 1.0]]
    assert emb.embed_query("abcd") == [4.0, 1.0]
    assert loaded == ["some-model"]  # loaded once


def test_stream_handler_shows_only_the_answer():
    from streaming import StreamHandler

    class Box:
        shown = []

        def markdown(self, text):
            self.shown.append(text)

    box = Box()
    handler = StreamHandler(box)
    for token in ["<think>", "plan the", " reply", "</think>", "Hel", "lo"]:
        handler.on_llm_new_token(token)
    assert box.shown[0] == "_Thinking..._"
    assert box.shown[-1] == "Hello"
    assert all("<think>" not in t for t in box.shown)

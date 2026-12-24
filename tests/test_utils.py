import pytest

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

        passage_embed = query_embed = embed  # what fastembed does for most models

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


def _fake_fastembed(monkeypatch, seen):
    import sys, types
    import numpy as np

    class FakeTextEmbedding:
        def __init__(self, model_name):
            pass

        def embed(self, texts):
            seen.extend(texts)
            return (np.array([float(len(t))]) for t in texts)

        passage_embed = query_embed = embed

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTextEmbedding))


def test_e5_models_get_the_query_and_passage_prefixes_they_need(monkeypatch):
    seen = []
    _fake_fastembed(monkeypatch, seen)
    emb = utils.FastEmbedEmbeddings("intfloat/multilingual-e5-large")
    emb.embed_documents(["abc"])
    emb.embed_query("xy")
    assert seen == ["passage: abc", "query: xy"]


def test_models_without_prefixes_get_the_text_as_it_is(monkeypatch):
    seen = []
    _fake_fastembed(monkeypatch, seen)
    emb = utils.FastEmbedEmbeddings()
    assert emb.model_name == utils.DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    emb.embed_documents(["abc"])
    emb.embed_query("xy")
    assert seen == ["abc", "xy"]


LISTED = [
    {"model": "plain/model", "description": "Text embeddings, Prefixes for queries/documents: not necessary, 2019 year."},
    {"model": "almost/plain", "description": "Text embeddings, Prefixes for queries/documents: not so necessary, 2019."},
    {"model": "needs/prefix", "description": "Text embeddings, Prefixes for queries/documents: necessary, 2024 year."},
    {"model": "own/template", "description": "Prefixes for queries/documents: `task: {query}` for query, none for documents."},
    {"model": "says/nothing", "description": "Text embeddings, English, 2024 year."},
    {"model": "intfloat/multilingual-e5-large", "description": "Multilingual, Prefixes for queries/documents: necessary."},
]


def test_embedding_model_problem_names_the_reason_a_model_cannot_be_used():
    assert utils.embedding_model_problem("plain/model", LISTED) is None
    assert utils.embedding_model_problem("almost/plain", LISTED) is None
    assert utils.embedding_model_problem("intfloat/multilingual-e5-large", LISTED) is None  # the app adds its prefixes
    assert "does not list" in utils.embedding_model_problem("typo/model", LISTED)
    for name in ("needs/prefix", "own/template", "says/nothing"):  # not known to work without prefixes
        assert "prefixes" in utils.embedding_model_problem(name, LISTED), name


def test_the_models_in_the_prefix_table_are_ones_fastembed_lists_and_does_not_prefix_itself():
    fastembed = pytest.importorskip("fastembed")
    listed = {m["model"]: m for m in fastembed.TextEmbedding.list_supported_models()}
    for name in utils.EMBEDDING_PREFIXES:
        assert name in listed, name
        assert "prefixes for queries/documents: not " not in listed[name]["description"].lower(), name


def test_the_prefixes_of_the_known_models_are_the_ones_their_cards_give():
    assert utils.EMBEDDING_PREFIXES["intfloat/multilingual-e5-large"] == ("query: ", "passage: ")
    assert utils.EMBEDDING_PREFIXES["google/embeddinggemma-300m"] == ("task: search result | query: ", "title: none | text: ")
    for name in ("Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B-Q"):  # an instruction for queries only
        query, passage = utils.EMBEDDING_PREFIXES[name]
        assert query == "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
        assert passage == ""


def test_queries_and_passages_go_through_fastembeds_own_entry_points_for_each(monkeypatch):
    import sys, types
    import numpy as np

    class TaskModel:  # reads a query and a passage differently, as jina-embeddings-v3 does
        def __init__(self, model_name):
            pass

        def query_embed(self, texts):
            return (np.array([1.0]) for _ in texts)

        def passage_embed(self, texts):
            return (np.array([2.0]) for _ in texts)

        def embed(self, texts):
            raise AssertionError("the plain embed() reads everything as one kind of text")

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TaskModel))
    emb = utils.FastEmbedEmbeddings("jinaai/jina-embeddings-v3")
    assert emb.embed_query("q") == [1.0]
    assert emb.embed_documents(["a", "b"]) == [[2.0], [2.0]]


def test_a_model_without_a_passage_prefix_gets_its_passages_as_they_are(monkeypatch):
    seen = []
    _fake_fastembed(monkeypatch, seen)
    emb = utils.FastEmbedEmbeddings("Qwen/Qwen3-Embedding-0.6B")
    emb.embed_documents(["abc"])
    emb.embed_query("xy")
    assert seen == ["abc", utils.EMBEDDING_PREFIXES["Qwen/Qwen3-Embedding-0.6B"][0] + "xy"]


def test_the_embedding_model_is_a_setting_with_a_safe_fallback(monkeypatch, caplog):
    chosen = {}
    monkeypatch.setattr(utils, "setting", lambda name: chosen.get(name))
    monkeypatch.setattr(utils, "embedding_model_problem", lambda name, supported=None: "nope" if name == "bad/model" else None)
    utils.configure_embedding_model.clear()
    assert utils.configure_embedding_model().model_name == utils.DEFAULT_EMBEDDING_MODEL
    chosen["EMBEDDING_MODEL"] = "good/model"
    utils.configure_embedding_model.clear()
    assert utils.configure_embedding_model().model_name == "good/model"
    chosen["EMBEDDING_MODEL"] = "bad/model"
    utils.configure_embedding_model.clear()
    with caplog.at_level("WARNING"):
        assert utils.configure_embedding_model().model_name == utils.DEFAULT_EMBEDDING_MODEL
    utils.configure_embedding_model.clear()

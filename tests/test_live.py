"""Tests that talk to a real model. They are skipped unless one is available, so CI and a plain
`python -m pytest` stay offline and free.

  Groq:    GROQ_API_KEY=gsk_... python -m pytest tests/test_live.py -v
           (GROQ_TEST_MODEL=... picks the model; by default the first one the key can use)
  Any of GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID also runs the
           failover test (the providers the pages use, asked in turn)
  Ollama:  start Ollama, run `ollama pull llama3.2:3b`, then the same command

The Groq RAG test also downloads the small fastembed embedding model on its first run.
"""
import os

import pytest
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.documents.base import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

import providers
import utils

pytestmark = pytest.mark.live

GROQ_KEY = os.environ.get("GROQ_API_KEY")
OLLAMA_MODEL = "llama3.2:3b"


def _ollama_ready():
    try:
        installed = utils.installed_ollama_models()
    except Exception:
        return False
    return bool(installed) and OLLAMA_MODEL in installed


def _groq():
    model = os.environ.get("GROQ_TEST_MODEL") or utils.list_groq_models(GROQ_KEY)[0]
    return ChatGroq(model=model, temperature=0, api_key=GROQ_KEY)


def _ollama():
    return ChatOllama(model=OLLAMA_MODEL, temperature=0, base_url=os.environ.get("OLLAMA_HOST") or None)


@pytest.fixture(params=[
    pytest.param("groq", marks=pytest.mark.skipif(not GROQ_KEY, reason="GROQ_API_KEY is not set")),
    pytest.param("ollama", marks=pytest.mark.skipif(not _ollama_ready(), reason=f"Ollama or {OLLAMA_MODEL} is not available")),
])
def llm(request):
    return _groq() if request.param == "groq" else _ollama()


def test_model_follows_a_simple_instruction(llm):
    reply = llm.invoke("Reply with the single word: pong")
    assert "pong" in utils.strip_think(str(reply.content)).lower()


def test_model_streams_text_in_pieces(llm):
    pieces = [str(chunk.content) for chunk in llm.stream("Count from 1 to 5, separated by commas.")]
    text = utils.strip_think("".join(pieces))
    assert len(pieces) > 1
    assert all(str(n) in text for n in range(1, 6))


@pytest.mark.skipif(not GROQ_KEY, reason="GROQ_API_KEY is not set")
def test_document_chat_answers_from_the_document_with_real_embeddings_and_model():
    docs = [Document(page_content="The Harbor Cafe opens at 7:45 am on weekdays and closes at 4 pm. "
                                  "Its owner is Marta Silva. " * 20, metadata={"source": "cafe.pdf", "page": 0})]
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vectordb = InMemoryVectorStore.from_documents(splits, utils.FastEmbedEmbeddings())
    retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 4})
    chain = ConversationalRetrievalChain.from_llm(llm=_groq(), retriever=retriever, return_source_documents=True)
    result = chain.invoke({"question": "What time does the Harbor Cafe open on weekdays?", "chat_history": []})
    assert "7:45" in utils.strip_think(result["answer"])
    assert result["source_documents"][0].metadata["source"] == "cafe.pdf"


@pytest.mark.skipif(not providers.configured(os.environ.get), reason="no provider key is set")
def test_failover_model_answers_and_streams_through_the_configured_providers():
    """What the pages use: the providers with a key in the environment, asked in turn."""
    model = providers.FailoverChat(providers=providers.configured(os.environ.get))
    assert "pong" in utils.strip_think(model.invoke("Reply with the single word: pong").content).lower()
    pieces = [chunk.content for chunk in model.stream("Count from 1 to 5, separated by commas.")]
    text = utils.strip_think("".join(pieces))
    assert len(pieces) > 1 and all(str(n) in text for n in range(1, 6))

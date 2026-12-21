import os
import re
import tempfile

import groq
import ollama
import streamlit as st
from streamlit.logger import get_logger
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage

import providers

logger = get_logger('Langchain-Chatbot')

# Open-source models served locally by Ollama (`ollama pull <name>`).
OLLAMA_MODELS = {
    "Llama 3.2 (3B)": "llama3.2:3b",
    "Llama 3.1 (8B)": "llama3.1:8b",
    "Qwen 2.5 (7B)": "qwen2.5:7b",
    "DeepSeek-R1 (8B)": "deepseek-r1:8b",
}

# Used only when Groq's model list cannot be fetched. Groq retires models often
# (https://console.groq.com/docs/deprecations), so the live list is preferred.
GROQ_FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
GROQ_PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"]
# Groq also hosts speech, guard and agentic-system models that cannot be used for plain chat.
GROQ_NON_CHAT = ("whisper", "tts", "orpheus", "guard", "safeguard", "embed", "compound")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove the <think>...</think> reasoning that models such as DeepSeek-R1 put before the answer.

    An unfinished block (still streaming) is removed as well, so only the answer is shown.
    """
    text = _THINK_BLOCK.sub("", text)
    return _THINK_OPEN.sub("", text).strip()


def filter_groq_chat_models(model_ids):
    """Keep chat models only, with the preferred ones first."""
    chat = sorted({m for m in model_ids if not any(tag in m.lower() for tag in GROQ_NON_CHAT)})
    first = [m for m in GROQ_PREFERRED if m in chat]
    return first + [m for m in chat if m not in first]


def list_groq_models(api_key: str):
    """Ask Groq which models this key can use. Raises groq.AuthenticationError for a bad key."""
    client = groq.Groq(api_key=api_key, timeout=15)
    return filter_groq_chat_models(m.id for m in client.models.list().data)


def installed_ollama_models():
    """Names of the models pulled in the local Ollama, or None when Ollama cannot be reached."""
    try:
        host = os.environ.get("OLLAMA_HOST") or None
        listed = ollama.Client(host=host, timeout=3).list()
        return {m.model for m in listed.models}
    except Exception:
        return None


HISTORY_PREFIX = "_history"


def get_history(name):
    """The conversation so far as LangChain messages, kept per browser session (never shared between users)."""
    return st.session_state.setdefault(HISTORY_PREFIX + "_" + name, [])


def reset_history(name):
    st.session_state[HISTORY_PREFIX + "_" + name] = []


def remember(history, question, answer):
    history.append(HumanMessage(question))
    history.append(AIMessage(answer))


def load_pdf_documents(files):
    """Read uploaded PDFs (objects with .name and .getvalue()) into documents.

    Each file is written to a private temporary folder that is deleted afterwards, so two sessions
    (or two files with the same name) never overwrite each other and nothing stays on disk.
    """
    from langchain_community.document_loaders import PyPDFLoader

    docs = []
    with tempfile.TemporaryDirectory() as folder:
        for i, file in enumerate(files):
            sub = os.path.join(folder, str(i))
            os.makedirs(sub)
            path = os.path.join(sub, os.path.basename(file.name) or "upload.pdf")
            with open(path, "wb") as f:
                f.write(file.getvalue())
            docs.extend(PyPDFLoader(path).load())
    return docs


# decorator
def enable_chat_history(func):

    # to clear chat history after switching chatbot
    current_page = func.__qualname__
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = current_page
    if st.session_state["current_page"] != current_page:
        for key in [k for k in st.session_state if str(k).startswith(HISTORY_PREFIX)]:
            del st.session_state[key]
        try:
            st.cache_resource.clear()
            del st.session_state["current_page"]
            del st.session_state["messages"]
        except KeyError:
            pass

    # to show chat history on ui
    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant", "content": "How can I help you?"}]
    for msg in st.session_state["messages"]:
        st.chat_message(msg["role"]).write(msg["content"])

    def execute(*args, **kwargs):
        func(*args, **kwargs)
    return execute


def display_msg(msg, author):
    """Method to display message on the UI

    Args:
        msg (str): message to display
        author (str): author of the message -user/assistant
    """
    st.session_state.messages.append({"role": author, "content": msg})
    st.chat_message(author).write(msg)


def setting(name):
    """A setting (API key, model name...) from the environment or from Streamlit's secrets, or None."""
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except Exception:  # no secrets file or an unreadable one
            value = None
    return str(value) if value else None


def local_provider():
    """The Ollama running on this machine (through its OpenAI-compatible API), or None."""
    installed = installed_ollama_models()
    if not installed:
        return None
    model = next((name for name in OLLAMA_MODELS.values() if name in installed), None)
    if model is None:
        return None
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if "://" not in host:
        host = "http://" + host
    return {"name": "ollama", "key": None, "model": model, "url": host.rstrip("/") + "/v1/chat/completions",
            "extra": {}}


def own_groq_provider():
    """Only when nothing is configured: the visitor's own Groq key, typed in the sidebar (the model is picked for
    them from what the key can use)."""
    groq_api_key = st.sidebar.text_input(
        label="Groq API Key",
        type="password",
        placeholder="gsk_...",
        key="SELECTED_GROQ_API_KEY"
    )
    if not groq_api_key:
        st.info("Add your Groq API key in the sidebar to start chatting. "
                "You can get a free key at https://console.groq.com/keys")
        st.stop()

    # One call both checks the key and tells us which models exist today; it is
    # repeated only when the key changes, not on every Streamlit rerun.
    if st.session_state.get("_groq_checked_key") != groq_api_key:
        try:
            st.session_state["_groq_models"] = list_groq_models(groq_api_key)
            st.session_state["_groq_checked_key"] = groq_api_key
        except groq.AuthenticationError:
            st.error("Authentication failed: the Groq API key was rejected.")
            st.stop()
        except Exception as e:  # network problem etc.: keep working with a known-good list
            logger.warning("Could not list Groq models: %s", e)
            st.session_state["_groq_models"] = GROQ_FALLBACK_MODELS
            st.session_state["_groq_checked_key"] = groq_api_key

    model = st.session_state["_groq_models"][0]
    return {"name": "groq", "key": groq_api_key, "model": model,
            "url": "https://api.groq.com/openai/v1/chat/completions", "extra": {}}


def configure_llm():
    """The chat model of every page: the configured hosted providers asked in turn (see providers.py), then a
    local Ollama when there is one. There is no model to choose. Without any of them the visitor is asked for their
    own Groq key."""
    found = providers.configured(setting)
    local = local_provider()
    if local:
        found.append(local)
    if not found:
        found = [own_groq_provider()]
    # the pages rebuild their chains when these change
    st.session_state["SELECTED_LLM"] = ",".join(p["name"] for p in found)
    st.session_state["SELECTED_GROQ_MODEL"] = ",".join(p["model"] for p in found)
    return providers.FailoverChat(providers=found)


def print_qa(cls, question, answer):
    log_str = "\nUsecase: {}\nQuestion: {}\nAnswer: {}\n" + "------" * 10
    logger.info(log_str.format(cls.__name__, question, answer))


class FastEmbedEmbeddings(Embeddings):
    """Local embeddings with fastembed (ONNX, no GPU or API key needed).

    LangChain's own wrapper compares version strings as text ("0.10.0" < "0.2.0") and refuses to
    start with fastembed 0.10 or newer, so a small wrapper is used instead. The model is loaded
    on first use, which keeps the pages that do not need it quick to open.
    """

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(list(texts))]

    def embed_query(self, text):
        return next(iter(self.model.embed([text]))).tolist()


@st.cache_resource
def configure_embedding_model():
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def sync_st_session():
    for k, v in st.session_state.items():
        st.session_state[k] = v

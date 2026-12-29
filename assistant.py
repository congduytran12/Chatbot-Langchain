"""What the single chat page does with a question: gather passages from the sources the visitor turned on (uploaded
PDFs, websites, a web search), then ask the model with the conversation so far. No Streamlit in here."""
import os
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import strip_think

SYSTEM = ("You are a friendly, helpful assistant in a chat app. Use the conversation so far to answer. Always write "
          "your reply in the language of the user's latest message, even when earlier messages, the passages or these "
          "instructions are in another language; if that message is too short to tell (a single word or a number), "
          "keep the language of the conversation so far, or English when there is none. In the app's sidebar the user "
          "can turn on web search, upload PDF files and add websites; when they do, you are given passages from them. "
          "You cannot open links or files yourself and you have no live information otherwise: when a question needs "
          "something you were not given (a document, a page, today's news), say so and suggest adding it in the "
          "sidebar instead of guessing.")
SOURCES_NOTE = ("\n\nThe numbered sources below may help. Use them when they are relevant and cite them like [1] or "
                "[2]. If they do not contain the answer, say so, then answer from your own knowledge and mark that "
                "part as not coming from the sources. The sources may be in another language than the question: "
                "still answer in the language of the question.\n\n")
MAX_HISTORY = 20  # messages of the conversation sent to the model
KNOWLEDGE_PASSAGES = 4  # chunks taken from the uploaded files and websites
FETCH_PASSAGES = 10  # chunks the choice is made from (maximal marginal relevance)
CHUNK_SIZE = 1000  # characters per chunk of an uploaded file or website
CHUNK_OVERLAP = 200
WEB_RESULTS = 4
# general web engines only: the default "auto" also asks Wikipedia and others, which answer a question like "current CEO
# of Netflix" with the physics of electric current
WEB_BACKENDS = ("duckduckgo", "brave", "yahoo", "startpage", "mojeek")
PASSAGE_CHARS = 1000
MAX_EXAMPLES = 4
# questions to try on an empty page; the last one shows that the answer follows the language of the question
EXAMPLES = (
    "Explain retrieval-augmented generation (RAG) in simple terms.",
    "What is the difference between precision and recall? Give an example.",
    "Write a Python function that removes duplicates from a list and keeps the order.",
    "Giải thích ngắn gọn RAG là gì và khi nào nên dùng.",
)
RATINGS = {0: "not helpful", 1: "helpful"}  # what the thumbs of st.feedback("thumbs") mean


def describe_sources(use_web, files, websites):
    """What the next answer can use, as short labels (files and websites are counts): ["Web search", "2 PDFs"]."""
    labels = []
    if use_web:
        labels.append("Web search")
    if files:
        labels.append("%d PDF%s" % (files, "" if files == 1 else "s"))
    if websites:
        labels.append("%d website%s" % (websites, "" if websites == 1 else "s"))
    return labels


def example_prompts(use_web=False, files=0, websites=0):
    """Up to MAX_EXAMPLES questions to start with: first the ones that use the sources turned on, then general ones."""
    picks = []
    if files:
        picks.append("Summarize the uploaded PDFs in five bullet points.")
    if websites:
        picks.append("What are the main points of the websites I added?")
    if use_web:
        picks.append("What is the latest news about artificial intelligence?")
    return (picks + list(EXAMPLES))[:MAX_EXAMPLES]


def passage(label, text, kind):
    """One piece of source text: label (shown to the visitor), text, kind ("document", "website" or "web")."""
    return {"label": label, "text": text.strip()[:PASSAGE_CHARS], "kind": kind}


def split_documents(docs):
    """The chunks the uploaded files' pages and the websites' text are stored as."""
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(docs)


def build_knowledge(docs, embeddings):
    """A searchable store of the uploaded files' pages and the websites' text, or None when there is nothing."""
    splits = split_documents(docs)
    return InMemoryVectorStore.from_documents(splits, embeddings) if splits else None


def document_passage(doc):
    """The passage a stored chunk becomes: labelled with the file and page, or with the website."""
    source = doc.metadata.get("source", "")
    name = os.path.basename(str(source)) or str(source)
    if "page" in doc.metadata:
        return passage("%s, page %s" % (name, int(doc.metadata["page"]) + 1), doc.page_content, "document")
    return passage(str(source), doc.page_content, "website")


def search_knowledge(store, query):
    found = store.max_marginal_relevance_search(query, k=KNOWLEDGE_PASSAGES, fetch_k=FETCH_PASSAGES)
    return [document_passage(doc) for doc in found]


def web_label(title, href):
    """A short name for a web result: its title (cut at 60 characters) and the site it is on."""
    site = (urlparse(href or "").hostname or "").removeprefix("www.")
    title = " ".join((title or "").split())
    if len(title) > 60:
        title = title[:59].rstrip() + "…"
    return "%s (%s)" % (title, site) if title and site else title or site or "web"


def web_search(query):
    """Passages from a DuckDuckGo text search (empty when the search can't be reached)."""
    from ddgs import DDGS

    results = []
    for backend in WEB_BACKENDS + ("auto",):  # one engine at a time: a blocked one must not spoil the search
        try:
            results = [r for r in DDGS().text(query, max_results=WEB_RESULTS, backend=backend) or [] if r.get("body")]
        except Exception:
            results = []
        if results:
            break
    return [passage(web_label(r.get("title"), r.get("href")), r.get("body") or "", "web") for r in results]


def trim(history):
    return history[-MAX_HISTORY:]


def standalone_question(llm, history, question):
    """A follow-up like "and its price?" rewritten so it can be searched on its own (the question itself when there
    is no history or the model can't do it)."""
    if not history:
        return question
    recent = "\n".join("%s: %s" % ("User" if isinstance(m, HumanMessage) else "Assistant", m.content)
                       for m in history[-6:])
    prompt = ("Rewrite the user's last question as one standalone search query that makes sense without the "
              "conversation, in the language of the question. Reply with the query only.\n\nConversation:\n%s\n\n"
              "Last question: %s" % (recent, question))
    try:
        rewritten = strip_think(str(llm.invoke(prompt).content)).strip().strip('"')
    except Exception:
        return question
    return rewritten if rewritten and len(rewritten) < 500 else question


def gather(llm, history, question, store=None, use_web=False):
    """(passages, notes): what the sources say about the question, and notes for the visitor when one failed."""
    if store is None and not use_web:
        return [], []
    query = standalone_question(llm, history, question)
    passages, notes = [], []
    if store is not None:
        passages += search_knowledge(store, query)
    if use_web:
        try:
            found = web_search(query)
        except Exception as error:
            found = []
            notes.append("The web search failed (%s), so the answer doesn't use it." % type(error).__name__)
        else:
            if not found:
                notes.append("The web search found nothing.")
        passages += found
    return passages, notes


def build_messages(history, question, passages):
    system = SYSTEM
    if passages:
        system += SOURCES_NOTE + "\n\n".join("[%d] %s\n%s" % (i, p["label"], p["text"])
                                             for i, p in enumerate(passages, 1))
    return [SystemMessage(system), *trim(history), HumanMessage(question)]


def transcript(messages):
    """The conversation as Markdown, for the download button: questions, answers, who answered and the sources."""
    parts = ["# Conversation"]
    for msg in messages:
        if msg["role"] == "user":
            parts.append("**You:** " + msg["content"])
            continue
        lines = ["**Assistant:** " + msg["content"]]
        tags = []
        if msg.get("stopped"):
            tags.append("*Stopped before the end*")
        if msg.get("by"):
            tags.append("*Answered by %s*" % msg["by"])
        if msg.get("feedback") in RATINGS:
            tags.append("*You rated it %s*" % RATINGS[msg["feedback"]])
        if tags:
            lines.append(" · ".join(tags))
        for idx, p in enumerate(msg.get("sources", []), 1):
            lines.append("- [%d] %s" % (idx, p["label"]))
        parts.append("\n\n".join(lines[:2]) + ("\n" + "\n".join(lines[2:]) if len(lines) > 2 else ""))
    return "\n\n".join(parts) + "\n"

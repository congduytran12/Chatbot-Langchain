import hashlib

import streamlit as st
import validators
from langchain_core.documents import Document

import assistant
import utils
from streaming import StreamHandler

st.set_page_config(page_title="Langchain Chatbot", page_icon="💬", layout="wide")
st.header("Chatbot")
st.caption("Ask anything. In the sidebar you can turn on web search, upload PDFs or add websites: the answers then "
           "use them and show where they came from.")

GREETING = "How can I help you?"
STOP_LABEL = ":stop_button: Stop"


def show_sources(passages, notes=()):
    for note in notes:
        st.caption(note)
    for idx, p in enumerate(passages, 1):
        with st.popover(":blue[[%d] *%s*]" % (idx, p["label"])):
            st.caption(p["text"])


def fingerprint(f):
    """What identifies an uploaded PDF: its name and its content. Two files with the same name stay apart, and a file
    replaced by another one with the same name and size is noticed."""
    return "pdf", f.name, hashlib.sha1(f.getvalue()).hexdigest()


def forget_sources():
    """Click handler of "Read the sources again": the next run reads every source anew (a website that was down may be up)."""
    st.session_state.pop("_kb_key", None)


def read_sources(files, websites):
    """The searchable store of the uploaded files and the websites, rebuilt only when they change. The sources
    that could not be read are reported in the sidebar and kept in st.session_state["_kb_failures"] (source: message,
    a source being fingerprint(file) or ("web", url)). The key is new on purpose: the previous version kept a list of
    names under "_kb_failed", which a session that stays open across an update must not be asked to read as a dict."""
    prints = [fingerprint(f) for f in files]
    key = (tuple(prints), tuple(sorted(websites)))
    if st.session_state.get("_kb_key") != key:
        docs, failed = [], {}
        with st.spinner("Reading your sources..."):
            for f, ident in zip(files, prints):
                try:
                    pages = utils.load_pdf_documents([f])
                except Exception:
                    failed[ident] = "Could not read %s" % f.name
                    continue
                if any(page.page_content.strip() for page in pages):
                    docs.extend(pages)
                else:
                    failed[ident] = "No text found in %s (scanned PDFs are not supported)" % f.name
            for url in websites:
                page = utils.scrape_website(url)
                if page.strip():
                    docs.append(Document(page_content=page, metadata={"source": url}))
                else:
                    failed[("web", url)] = "Could not read %s" % url
            st.session_state["_kb"] = assistant.build_knowledge(docs, utils.configure_embedding_model())
        st.session_state["_kb_key"] = key
        st.session_state["_kb_failures"] = failed
    failures = st.session_state.get("_kb_failures", {})
    for message in failures.values():
        st.sidebar.error(message)
    if any(source[0] == "web" for source in failures):  # a website may only have been down for a moment
        st.sidebar.button("Read the sources again", on_click=forget_sources)
    return st.session_state.get("_kb")


def show_active_sources(use_web, files, websites):
    """One line under the title with what the next answer can use (the sidebar is hidden on a phone). Files and
    websites that could not be read are not counted. Returns the number of PDFs and of websites counted."""
    failed = st.session_state.get("_kb_failures", {})
    n_files = sum(1 for f in files if fingerprint(f) not in failed)
    n_sites = sum(1 for url in websites if ("web", url) not in failed)
    labels = assistant.describe_sources(use_web, n_files, n_sites)
    if labels:
        st.caption("Sources on: " + " ".join(":blue-badge[%s]" % label for label in labels))
    else:
        st.caption("No sources are on, so the answers come from the model alone.")
    return n_files, n_sites


def pick_example(prompt):
    """Click handler of an example question: it is asked as if the visitor had typed it."""
    st.session_state["_picked"] = prompt


def show_examples(prompts):
    st.caption("Try one of these:")
    for prompt in prompts:
        # no key: utils.sync_st_session() writes every keyed value back at the start of a run, which a button forbids
        st.button(prompt, on_click=pick_example, args=(prompt,))


def rate_answer(idx):
    """Click handler of the thumbs under answer number idx: the rating is kept with the message (it goes into the
    downloaded chat) and written to the log, where the owner of the app can read it."""
    messages = st.session_state.get("messages", [])
    if idx >= len(messages):
        return
    rating = st.session_state.get("feedback_%d" % idx)
    messages[idx]["feedback"] = rating
    if rating in assistant.RATINGS:
        question = messages[idx - 1]["content"] if idx else ""
        utils.logger.info("Feedback: %s (answered by %s) for: %s", assistant.RATINGS[rating],
                          messages[idx].get("by") or "?", " ".join(question.split())[:80])


def show_rating(idx):
    st.feedback("thumbs", key="feedback_%d" % idx, on_change=rate_answer, args=(idx,))


def settle_pending(messages, history):
    """Keep an answer that was cut short. While an answer is written, st.session_state["_pending"] holds its question
    and the text so far. The "Stop" button, the Stop of Streamlit and a new question typed meanwhile all end that run
    half way, so the next run finds it here: the text written so far becomes the answer, marked as stopped (and joins the
    conversation the model sees). A question that got no text at all is taken back, as when no model could answer."""
    pending = st.session_state.pop("_pending", None)
    if not pending or not messages or messages[-1] != {"role": "user", "content": pending["question"]}:
        return
    partial = pending.get("partial", "").strip()
    if not partial:
        messages.pop()
        return
    messages.append({"role": "assistant", "content": partial, "sources": pending.get("sources", []),
                     "by": pending.get("by", ""), "stopped": True})
    utils.remember(history, pending["question"], partial)


def sidebar():
    """The sources the visitor turned on: (use_web, uploaded files, websites)."""
    st.sidebar.header("Sources")
    use_web = st.sidebar.toggle("Search the web", key="use_web",
                                help="Look the question up on the web (DuckDuckGo) and answer from what is found.")
    files = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    st.session_state.setdefault("websites", [])
    with st.sidebar.form("add_website", border=False):  # a form, so that Enter in the box adds the website too
        url = st.text_input("Add a website", placeholder="https://")
        add = st.form_submit_button(":heavy_plus_sign: Add website")
    if add:
        if url.startswith("http") and validators.url(url):
            if url not in st.session_state["websites"]:
                st.session_state["websites"].append(url)
        else:
            st.sidebar.error("Invalid URL! Please check the website address.", icon="⚠️")
    if st.session_state["websites"]:
        st.sidebar.info("Websites:\n" + "\n".join("- " + w for w in st.session_state["websites"]))
        if st.sidebar.button("Remove websites"):
            st.session_state["websites"] = []
            st.rerun()
    st.sidebar.divider()
    if st.session_state.get("messages"):
        st.sidebar.download_button("Download this chat", assistant.transcript(st.session_state["messages"]),
                                   file_name="conversation.md", mime="text/markdown")
    if st.sidebar.button("New conversation"):
        st.session_state["messages"] = []
        utils.reset_history("chat")
        for key in [k for k in st.session_state if str(k).startswith("feedback_")]:
            del st.session_state[key]
        st.rerun()
    return use_web, files, list(st.session_state["websites"])


def main():
    utils.sync_st_session()
    llm = utils.configure_llm()
    messages = st.session_state.setdefault("messages", [])
    history = utils.get_history("chat")
    settle_pending(messages, history)
    use_web, files, websites = sidebar()
    store = read_sources(files, websites)
    n_files, n_sites = show_active_sources(use_web, files, websites)

    picked = st.session_state.pop("_picked", None)
    start = st.empty()  # the greeting and the examples; taken away as soon as the first question comes
    if not messages and picked is None:
        with start.container():
            st.chat_message("assistant").write(GREETING)
            show_examples(assistant.example_prompts(use_web, n_files, n_sites))
    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            show_sources(msg.get("sources", []))
            if msg.get("stopped"):
                st.caption("Stopped before the end.")
            if msg.get("by"):
                st.caption("Answered by " + msg["by"])
            if msg["role"] == "assistant":
                show_rating(idx)

    question = st.chat_input(placeholder="Ask me anything!") or picked
    if not question:
        return
    start.empty()
    messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    pending = st.session_state["_pending"] = {"question": question, "partial": "", "by": "", "sources": []}
    with st.chat_message("assistant"):
        reply, stop = st.empty(), st.empty()
        # no key: utils.sync_st_session() writes every keyed value back at the start of a run, which a button forbids
        stop.button(STOP_LABEL, help="Stop the answer. What is written so far stays in the chat.")
        try:
            with reply.container(), st.spinner("Looking at your sources..." if (store is not None or use_web) else "Thinking..."):
                passages, notes = assistant.gather(llm, history, question, store, use_web)
            pending["sources"] = passages
            st_cb = StreamHandler(reply, pending=pending, by=lambda: getattr(llm, "answered_by", ""))
            result = llm.invoke(assistant.build_messages(history, question, passages), {"callbacks": [st_cb]})
        except Exception as error:
            st.session_state.pop("_pending", None)
            messages.pop()
            st.error("No model could answer right now (%s). Please try again in a moment." % type(error).__name__)
            utils.logger.warning("Answer failed: %s", error)
            return
        finally:
            stop.empty()  # also when the run is stopped or replaced: the button is only for an answer being written
        response = utils.strip_think(str(result.content))
        show_sources(passages, notes)
        by = getattr(llm, "answered_by", "")
        if by:
            st.caption("Answered by " + by)
        show_rating(len(messages))
    st.session_state.pop("_pending", None)
    utils.remember(history, question, response)
    messages.append({"role": "assistant", "content": response, "sources": passages, "by": by})
    utils.print_qa("Chatbot", question, response)


main()

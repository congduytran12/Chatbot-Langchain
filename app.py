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


def show_sources(passages, notes=()):
    for note in notes:
        st.caption(note)
    for idx, p in enumerate(passages, 1):
        with st.popover(":blue[[%d] *%s*]" % (idx, p["label"])):
            st.caption(p["text"])


def read_sources(files, websites):
    """The searchable store of the uploaded files and the websites, rebuilt only when they change."""
    key = (tuple((f.name, f.size) for f in files), tuple(sorted(websites)))
    if st.session_state.get("_kb_key") != key:
        docs, failed = [], []
        with st.spinner("Reading your sources..."):
            for f in files:
                try:
                    docs.extend(utils.load_pdf_documents([f]))
                except Exception:
                    failed.append(f.name)
            for url in websites:
                page = utils.scrape_website(url)
                if page.strip():
                    docs.append(Document(page_content=page, metadata={"source": url}))
                else:
                    failed.append(url)
            st.session_state["_kb"] = assistant.build_knowledge(docs, utils.configure_embedding_model())
        st.session_state["_kb_key"] = key
        st.session_state["_kb_failed"] = failed
    for name in st.session_state.get("_kb_failed", []):
        st.sidebar.error("Could not read %s" % name)
    return st.session_state.get("_kb")


def sidebar():
    """The sources the visitor turned on: (use_web, uploaded files, websites)."""
    st.sidebar.header("Sources")
    use_web = st.sidebar.toggle("Search the web", key="use_web",
                                help="Look the question up on the web (DuckDuckGo) and answer from what is found.")
    files = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    st.session_state.setdefault("websites", [])
    url = st.sidebar.text_input("Add a website", placeholder="https://")
    if st.sidebar.button(":heavy_plus_sign: Add website"):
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
        st.rerun()
    return use_web, files, list(st.session_state["websites"])


def main():
    utils.sync_st_session()
    llm = utils.configure_llm()
    use_web, files, websites = sidebar()
    store = read_sources(files, websites)

    messages = st.session_state.setdefault("messages", [])
    history = utils.get_history("chat")
    if not messages:
        st.chat_message("assistant").write(GREETING)
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            show_sources(msg.get("sources", []))
            if msg.get("by"):
                st.caption("Answered by " + msg["by"])

    question = st.chat_input(placeholder="Ask me anything!")
    if not question:
        return
    messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking at your sources..." if (store is not None or use_web) else "Thinking..."):
                passages, notes = assistant.gather(llm, history, question, store, use_web)
            st_cb = StreamHandler(st.empty())
            result = llm.invoke(assistant.build_messages(history, question, passages), {"callbacks": [st_cb]})
        except Exception as error:
            messages.pop()
            st.error("No model could answer right now (%s). Please try again in a moment." % type(error).__name__)
            utils.logger.warning("Answer failed: %s", error)
            return
        response = utils.strip_think(str(result.content))
        show_sources(passages, notes)
        by = getattr(llm, "answered_by", "")
        if by:
            st.caption("Answered by " + by)
    utils.remember(history, question, response)
    messages.append({"role": "assistant", "content": response, "sources": passages, "by": by})
    utils.print_qa("Chatbot", question, response)


main()

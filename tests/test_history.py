"""Conversation history is kept per session, and uploaded PDFs never stay on disk."""
import io
import os
import tempfile

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

import utils


class Upload:
    """What st.file_uploader returns: a name and the bytes."""

    def __init__(self, name):
        self.name = name
        buffer = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(buffer)
        self._data = buffer.getvalue()

    def getvalue(self):
        return self._data


def test_remember_adds_the_question_and_the_answer():
    history = []
    utils.remember(history, "Hi", "Hello!")
    assert history == [HumanMessage("Hi"), AIMessage("Hello!")]


def test_the_prompt_sees_earlier_turns():
    prompt = ChatPromptTemplate.from_messages([("system", "be nice"), MessagesPlaceholder("history"), ("human", "{input}")])
    chain = prompt | FakeListChatModel(responses=["ok"]) | StrOutputParser()
    history = [HumanMessage("My name is Duy"), AIMessage("Nice to meet you")]
    messages = prompt.invoke({"input": "What is my name?", "history": history}).to_messages()
    assert [m.content for m in messages] == ["be nice", "My name is Duy", "Nice to meet you", "What is my name?"]
    assert chain.invoke({"input": "x", "history": history}) == "ok"


def test_history_is_per_session_and_resets_on_page_change():
    def script():
        import streamlit as st
        import utils

        history = utils.get_history("demo")
        if "added" not in st.session_state:
            history.append("x")
            st.session_state["added"] = True
        st.write(len(history))

    one = AppTest.from_function(script).run()
    assert one.markdown[0].value.strip("`") == "1"
    one.run()
    assert one.markdown[0].value.strip("`") == "1"  # the same session keeps its history across reruns
    two = AppTest.from_function(script).run()
    assert two.markdown[0].value.strip("`") == "1"  # a second session has its own list
    assert len(one.session_state["_history_demo"]) == 1 and len(two.session_state["_history_demo"]) == 1


def test_switching_page_clears_the_history():
    def script():
        import streamlit as st
        import utils

        utils.get_history("demo").append("x")

        @utils.enable_chat_history
        def page():
            pass
        page()
        st.write(len(utils.get_history("demo")))

    at = AppTest.from_function(script).run()
    assert at.markdown[-1].value.strip("`") == "1"
    at.session_state["current_page"] = "another page"
    at.run()
    assert at.markdown[-1].value.strip("`") == "0"  # the page change wiped the history


def test_pdf_loading_leaves_nothing_behind_and_keeps_same_names_apart():
    before = set(os.listdir(tempfile.gettempdir()))
    docs = utils.load_pdf_documents([Upload("report.pdf"), Upload("report.pdf")])
    assert len(docs) == 2
    assert {os.path.basename(d.metadata["source"]) for d in docs} == {"report.pdf"}
    assert len({d.metadata["source"] for d in docs}) == 2  # different folders, no overwriting
    assert set(os.listdir(tempfile.gettempdir())) == before
    assert not os.path.exists("tmp")


def test_a_path_in_the_file_name_cannot_escape_the_temporary_folder():
    docs = utils.load_pdf_documents([Upload("../../evil.pdf")])
    assert os.path.basename(docs[0].metadata["source"]) == "evil.pdf"

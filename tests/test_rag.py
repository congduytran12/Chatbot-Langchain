from langchain_classic.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.documents.base import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from utils import remember
from langchain_text_splitters import RecursiveCharacterTextSplitter


def test_retrieval_chain_answers_and_returns_sources():
    docs = [Document(page_content="The office opens at 9 am. " * 60, metadata={"source": "a.pdf", "page": 0})]
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vectordb = DocArrayInMemorySearch.from_documents(splits, DeterministicFakeEmbedding(size=16))
    retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 4})
    seen = []

    class Recording(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            seen.append(" ".join(str(m.content) for m in messages))
            return super()._call(messages, *args, **kwargs)

    llm = Recording(responses=["It opens at 9 am.", "standalone 2", "Yes, 9 am."])
    chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever,
                                                  return_source_documents=True)
    history = []
    first = chain.invoke({"question": "When does the office open?", "chat_history": history})
    assert first["answer"] == "It opens at 9 am."
    assert first["source_documents"] and first["source_documents"][0].metadata["source"] == "a.pdf"
    remember(history, "When does the office open?", first["answer"])
    chain.invoke({"question": "Really?", "chat_history": history})
    # the follow-up is rewritten into a standalone question, and that prompt contains the history we passed in
    assert len(seen) == 3 and "It opens at 9 am." in seen[1] and "Really?" in seen[1]

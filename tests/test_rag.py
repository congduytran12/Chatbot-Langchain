from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.documents.base import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_text_splitters import RecursiveCharacterTextSplitter


def test_retrieval_chain_answers_and_returns_sources():
    docs = [Document(page_content="The office opens at 9 am. " * 60, metadata={"source": "a.pdf", "page": 0})]
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vectordb = DocArrayInMemorySearch.from_documents(splits, DeterministicFakeEmbedding(size=16))
    retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 4})
    memory = ConversationBufferMemory(memory_key="chat_history", output_key="answer", return_messages=True)
    llm = FakeListChatModel(responses=["It opens at 9 am.", "standalone 2", "Yes, 9 am."])
    chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory,
                                                  return_source_documents=True)
    first = chain.invoke({"question": "When does the office open?"})
    assert first["answer"] == "It opens at 9 am."
    assert first["source_documents"] and first["source_documents"][0].metadata["source"] == "a.pdf"
    chain.invoke({"question": "Really?"})
    assert len(memory.chat_memory.messages) == 4  # the chain remembers the conversation

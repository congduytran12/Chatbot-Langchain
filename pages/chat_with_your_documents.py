import os
import utils
import streamlit as st
from streaming import StreamHandler

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


st.set_page_config(page_title="ChatPDF")
st.header('Chat with your documents (Basic RAG)')
st.write('Has access to custom documents and can respond to user queries by referring to the content within those documents')

class CustomDocChatbot:

    def __init__(self):
        utils.sync_st_session()
        self.llm = utils.configure_llm()
        self.embedding_model = utils.configure_embedding_model()

    def setup_qa_chain(self, uploaded_files):
        # Load documents
        docs = utils.load_pdf_documents(uploaded_files)
        
        # Split documents and store in vector db
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)
        vectordb = InMemoryVectorStore.from_documents(splits, self.embedding_model)

        # Define retriever
        retriever = vectordb.as_retriever(
            search_type='mmr',
            search_kwargs={'k':2, 'fetch_k':4}
        )

        # Setup LLM and QA chain
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
            verbose=False
        )
        return qa_chain

    @utils.enable_chat_history
    def main(self):

        # User Inputs
        uploaded_files = st.sidebar.file_uploader(label='Upload PDF files', type=['pdf'], accept_multiple_files=True)
        if not uploaded_files:
            st.info("Upload one or more PDF files in the sidebar to start chatting.")
            st.stop()

        user_query = st.chat_input(placeholder="Ask me anything!")

        if uploaded_files and user_query:
            # Embedding the PDFs happens once per set of files (and model).
            # Rebuilding them on every question would be slow.
            key = (tuple((f.name, f.size) for f in uploaded_files), st.session_state.get("SELECTED_LLM"),
                   st.session_state.get("SELECTED_GROQ_MODEL"))
            if st.session_state.get("_doc_chain_key") != key:
                with st.spinner('Analyzing documents..'):
                    st.session_state["_doc_chain"] = self.setup_qa_chain(uploaded_files)
                st.session_state["_doc_chain_key"] = key
                utils.reset_history("documents")
            qa_chain = st.session_state["_doc_chain"]
            history = utils.get_history("documents")

            utils.display_msg(user_query, 'user')

            with st.chat_message("assistant"):
                st_cb = StreamHandler(st.empty())
                result = qa_chain.invoke(
                    {"question": user_query, "chat_history": history},
                    {"callbacks": [st_cb]}
                )
                response = utils.strip_think(result["answer"])
                utils.remember(history, user_query, response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                utils.print_qa(CustomDocChatbot, user_query, response)

                # to show references
                for idx, doc in enumerate(result['source_documents'],1):
                    filename = os.path.basename(doc.metadata['source'])
                    page_num = doc.metadata['page']
                    ref_title = f":blue[Reference {idx}: *{filename} - page.{page_num}*]"
                    with st.popover(ref_title):
                        st.caption(doc.page_content)

if __name__ == "__main__":
    obj = CustomDocChatbot()
    obj.main()
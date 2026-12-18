import utils
import streamlit as st
from streaming import StreamHandler

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

st.set_page_config(page_title="Context aware chatbot")
st.header('Context aware chatbot')
st.write('Enhancing Chatbot Interactions through Context Awareness')

class ContextChatbot:

    def __init__(self):
        utils.sync_st_session()
        self.llm = utils.configure_llm()
    
    def setup_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a friendly, helpful assistant. Use the conversation so far to answer."),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ])
        return prompt | self.llm | StrOutputParser()
    
    @utils.enable_chat_history
    def main(self):
        chain = self.setup_chain()
        history = utils.get_history("context")
        user_query = st.chat_input(placeholder="Ask me anything!")
        if user_query:
            utils.display_msg(user_query, 'user')
            with st.chat_message("assistant"):
                st_cb = StreamHandler(st.empty())
                result = chain.invoke(
                    {"input": user_query, "history": history},
                    {"callbacks": [st_cb]}
                )
                response = utils.strip_think(result)
                utils.remember(history, user_query, response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                utils.print_qa(ContextChatbot, user_query, response)

if __name__ == "__main__":
    obj = ContextChatbot()
    obj.main()
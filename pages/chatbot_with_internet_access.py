import utils
import streamlit as st
from prompts import REACT_CHAT_PROMPT

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.callbacks import StreamlitCallbackHandler
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.tools import Tool

st.set_page_config(page_title="ChatNet")
st.header('Chatbot with Internet Access')
st.write('Equipped with internet access, enables users to ask questions about recent events')

class InternetChatbot:

    def __init__(self):
        utils.sync_st_session()
        self.llm = utils.configure_llm()

    # @st.cache_resource(show_spinner='Connecting..')
    def setup_agent(_self):
        # Define tool
        ddg_search = DuckDuckGoSearchRun()
        tools = [
            Tool(
                name="DuckDuckGoSearch",
                func=ddg_search.run,
                description="Useful for when you need to answer questions about current events. You should ask targeted questions",
            )
        ]

        # Prompt in prompts.py - can modify this
        prompt = REACT_CHAT_PROMPT

        # Setup LLM and Agent
        agent = create_react_agent(_self.llm, tools, prompt)
        return AgentExecutor(agent=agent, tools=tools, verbose=False)

    @utils.enable_chat_history
    def main(self):
        agent_executor = self.setup_agent()
        history = utils.get_history("internet")
        user_query = st.chat_input(placeholder="Ask me anything!")
        if user_query:
            utils.display_msg(user_query, 'user')
            with st.chat_message("assistant"):
                st_cb = StreamlitCallbackHandler(st.container())
                result = agent_executor.invoke(
                    {"input": user_query, "chat_history": history},
                    {"callbacks": [st_cb]}
                )
                response = utils.strip_think(result["output"])
                utils.remember(history, user_query, response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.write(response)
                utils.print_qa(InternetChatbot, user_query, response)


if __name__ == "__main__":
    obj = InternetChatbot()
    obj.main()
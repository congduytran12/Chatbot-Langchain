from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import Tool

from prompts import REACT_CHAT_PROMPT


def test_react_prompt_has_the_variables_the_agent_needs():
    assert {"tools", "tool_names", "chat_history", "input", "agent_scratchpad"} <= set(REACT_CHAT_PROMPT.input_variables)


def test_agent_uses_a_tool_and_then_answers():
    calls = []
    tool = Tool(name="Search", description="web search", func=lambda q: calls.append(q) or "Paris is the capital.")
    llm = FakeListChatModel(responses=[
        "Thought: Do I need to use a tool? Yes\nAction: Search\nAction Input: capital of France",
        "Thought: Do I need to use a tool? No\nFinal Answer: The capital of France is Paris.",
    ])
    memory = ConversationBufferMemory(memory_key="chat_history")
    agent = create_react_agent(llm, [tool], REACT_CHAT_PROMPT)
    result = AgentExecutor(agent=agent, tools=[tool], memory=memory).invoke(
        {"input": "Capital of France?", "chat_history": memory.chat_memory.messages})
    assert calls == ["capital of France"]
    assert result["output"] == "The capital of France is Paris."

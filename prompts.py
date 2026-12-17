from langchain_core.prompts import PromptTemplate

# ReAct prompt for the chatbot with internet access. It used to be downloaded from LangChain Hub
# (hwchase17/react-chat) every time the page loaded, which broke the page without access to that
# service; keeping it here also makes it easy to tune for smaller local models.
REACT_CHAT_TEMPLATE = """You are a helpful assistant. Answer the user's questions, and use tools when they help.

TOOLS:
------

You have access to the following tools:

{tools}

To use a tool, use exactly this format:

```
Thought: Do I need to use a tool? Yes
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
```

When you have a response to say to the Human, or if you do not need to use a tool, you MUST use exactly this format:

```
Thought: Do I need to use a tool? No
Final Answer: [your response here]
```

Begin!

Previous conversation history:
{chat_history}

New input: {input}
{agent_scratchpad}"""

REACT_CHAT_PROMPT = PromptTemplate.from_template(REACT_CHAT_TEMPLATE)

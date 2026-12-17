from langchain_core.callbacks import BaseCallbackHandler

from utils import strip_think


class StreamHandler(BaseCallbackHandler):

    def __init__(self, container, initial_text=""):
        self.container = container
        self.text = initial_text

    def on_llm_new_token(self, token: str, **kwargs):
        self.text += token
        # reasoning models (DeepSeek-R1) stream <think>...</think> first: show only the answer
        shown = strip_think(self.text)
        self.container.markdown(shown if shown else "_Thinking..._")

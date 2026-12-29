from langchain_core.callbacks import BaseCallbackHandler

from utils import strip_think


class StreamHandler(BaseCallbackHandler):

    def __init__(self, container, initial_text="", pending=None, by=None):
        self.container = container
        self.text = initial_text
        # pending: a dict that keeps what is on screen ("partial") and who is answering ("by"), so that an answer
        # that is stopped half way is not lost; by: a function that gives the name of the provider that is answering
        self.pending = pending
        self.by = by

    def on_llm_new_token(self, token: str, **kwargs):
        self.text += token
        # reasoning models (DeepSeek-R1) stream <think>...</think> first: show only the answer
        shown = strip_think(self.text)
        if self.pending is not None:
            # before drawing: a click on "Stop" interrupts the script inside the drawing call below
            self.pending["partial"] = shown
            if self.by:
                self.pending["by"] = self.by()
        self.container.markdown(shown if shown else "_Thinking..._")

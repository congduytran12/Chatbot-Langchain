# Chatbot Simple Implementations With Langchain And Streamlit

[![tests](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml)

**Live demo:** https://congduytran12-langchain-chatbots.streamlit.app. Paste your own free [Groq API key](https://console.groq.com/keys) in the sidebar; local Ollama models are only available when you run the app yourself.

Five small chatbots built with [LangChain](https://www.langchain.com/) and [Streamlit](https://streamlit.io/). Each one runs either on a **local open-source model through Ollama** (Llama 3.2, Llama 3.1, Qwen 2.5, DeepSeek-R1) or on a **hosted model through the Groq API**, and you choose the model in the sidebar.

## Chatbots

- **Basic Chatbot**: talks to the LLM, one question at a time.
- **Context aware chatbot**: remembers the conversation (kept per browser session, not shared between users) and answers accordingly.
- **Chatbot with Internet Access**: a ReAct agent that searches the web (DuckDuckGo) to answer questions about recent events.
- **Chat with your documents**: upload PDFs and ask questions about them (retrieval-augmented generation, with the pages it used shown as references).
- **Chat with Websites**: add web pages and ask questions about their content.

## Models

| Where | Models | Notes |
|---|---|---|
| Ollama (local) | `llama3.2:3b`, `llama3.1:8b`, `qwen2.5:7b`, `deepseek-r1:8b` | The sidebar lists the ones you have pulled. DeepSeek-R1's `<think>` reasoning is hidden and only the answer is shown. |
| Groq API | whatever your key can use | The app asks Groq which models exist when you enter a key, so it keeps working when Groq retires a model. |

Groq retires models often, see [their deprecation list](https://console.groq.com/docs/deprecations). When this project was started it was used with DeepSeek-R1 and Llama 4 on Groq, and both have since been shut down there. To run DeepSeek-R1 today, use it locally through Ollama.

## Setup

Python 3.11 to 3.13.

```shell
pip install -r requirements.txt
```

### Local models with Ollama

1. Install Ollama from https://ollama.com/download
2. Pull the models you want:

```shell
ollama pull llama3.2:3b && ollama pull qwen2.5:7b      # add llama3.1:8b and deepseek-r1:8b if you like
```

### Groq API

Create a key at https://console.groq.com/keys and paste it into the sidebar when you choose "Groq API".

### Run

```shell
streamlit run app.py
```

Open http://localhost:8501.

### Run with Docker

```shell
docker compose up --build
```

This starts the app, an Ollama server and a one-off job that downloads `llama3.2:3b` and `qwen2.5:7b` into a volume (a few GB, only the first time). Choose other models with `OLLAMA_MODELS="llama3.2:3b deepseek-r1:8b" docker compose up`. To use only Groq, `docker build -t chatbot-langchain . && docker run -p 8501:8501 chatbot-langchain` is enough.

## Tests

```shell
pip install -r requirements-dev.txt
python -m pytest
```

The tests do not need Ollama or a Groq key: they check that every page loads (with and without Ollama running), the model selection and the reasoning filter, the retrieval chain and the agent loop with fake models. `tests/test_live.py` talks to a real model and is skipped unless one is available:

```shell
GROQ_API_KEY=gsk_... python -m pytest tests/test_live.py -v   # Groq (GROQ_TEST_MODEL picks the model)
ollama pull llama3.2:3b && python -m pytest tests/test_live.py -v   # local Ollama
```

It checks a plain reply, token streaming and, with Groq, a document question answered through the real embeddings and model.

## Project layout

```
app.py                    home page
pages/                    one file per chatbot
utils.py                  model selection (Ollama / Groq), chat history, embeddings
streaming.py              streams tokens to the page
prompts.py                ReAct prompt of the internet chatbot
tests/                    pytest
Dockerfile, docker-compose.yml
```

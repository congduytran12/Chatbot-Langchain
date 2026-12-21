# Chatbot Simple Implementations With Langchain And Streamlit

[![tests](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml)

**Live demo:** https://congduytran12-langchain-chatbots.streamlit.app. It answers with shared provider keys when the owner has set them; otherwise it asks for your own free [Groq API key](https://console.groq.com/keys) in the sidebar. Local Ollama models are only available when you run the app yourself.

Five small chatbots built with [LangChain](https://www.langchain.com/) and [Streamlit](https://streamlit.io/). There is **no model to choose**: each chatbot asks several hosted providers in turn (Groq, OpenRouter, Gemini, Cloudflare Workers AI) and moves on to the next one at once when a provider fails or is rate limited. A local Ollama model is used when there is one.

## Chatbots

- **Basic Chatbot**: talks to the LLM, one question at a time.
- **Context aware chatbot**: remembers the conversation (kept per browser session, not shared between users) and answers accordingly.
- **Chatbot with Internet Access**: a ReAct agent that searches the web (DuckDuckGo) to answer questions about recent events.
- **Chat with your documents**: upload PDFs and ask questions about them (retrieval-augmented generation, with the pages it used shown as references).
- **Chat with Websites**: add web pages and ask questions about their content.

## Models

The providers with a key are asked in this order (`providers.py`), and the answer streams from the first one that works:

| Provider | Key | Model (override) |
|---|---|---|
| Groq | `GROQ_API_KEY` | `openai/gpt-oss-120b` (`GROQ_MODEL`) |
| OpenRouter | `OPENROUTER_API_KEY` | `nvidia/nemotron-3-ultra` (`OPENROUTER_MODEL`) |
| Gemini | `GEMINI_API_KEY` | `gemini-3.8-flash` (`GEMINI_MODEL`) |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | `@cf/openai/gpt-oss-120b` (`CLOUDFLARE_MODEL`) |
| Ollama (local) | none | the first of `llama3.2:3b`, `llama3.1:8b`, `qwen2.5:7b`, `deepseek-r1:8b` that you have pulled |

A provider that answers 429 rests for the time it asks (a minute when it doesn't say) and is tried last meanwhile. Each hosted provider also has an optional `<NAME>_API_URL` override, and all of them speak the OpenAI chat format. If a provider breaks half way through an answer the page shows an error instead of a second answer, because the text already shown can't be taken back. DeepSeek-R1's `<think>` reasoning is hidden and only the answer is shown.

If no key is set and Ollama isn't running, the page asks the visitor for their own Groq key in the sidebar (the model is picked from what the key can use).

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

### Hosted providers

Set the keys of the providers you want as environment variables, or in `.streamlit/secrets.toml` (on Streamlit Community Cloud: the app's Settings > Secrets). One key is enough; more of them give a fallback:

```toml
GROQ_API_KEY = "gsk_..."
OPENROUTER_API_KEY = "sk-or-..."
GEMINI_API_KEY = "..."
```

Keys are read on the server and are never typed into the page. A public app with shared keys lets visitors use your quota, so give each key a spending limit.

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

The tests do not need Ollama or a key: they check that every page loads (with providers, with only Ollama, and with neither), the provider failover against a local fake server (429, errors, empty and broken answers, streaming, the chains and the agent on top of it), the reasoning filter, the retrieval chain and the agent loop with fake models. `tests/test_live.py` talks to a real model and is skipped unless one is available:

```shell
GROQ_API_KEY=gsk_... python -m pytest tests/test_live.py -v   # Groq (GROQ_TEST_MODEL picks the model); the other providers' keys run the failover test too
ollama pull llama3.2:3b && python -m pytest tests/test_live.py -v   # local Ollama
```

It checks a plain reply, token streaming and, with Groq, a document question answered through the real embeddings and model.

## Project layout

```
app.py                    home page
pages/                    one file per chatbot
providers.py              the failover chat model (Groq, OpenRouter, Gemini, Cloudflare)
utils.py                  which providers to use, chat history, embeddings
streaming.py              streams tokens to the page
prompts.py                ReAct prompt of the internet chatbot
tests/                    pytest
Dockerfile, docker-compose.yml
```

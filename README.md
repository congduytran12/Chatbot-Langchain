# Chatbot Simple Implementations With Langchain And Streamlit

[![tests](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Chatbot-Langchain/actions/workflows/lint.yml)

**Live demo:** https://congduytran12-langchain-chatbots.streamlit.app. It answers with shared provider keys when the owner has set them; otherwise it asks for your own free [Groq API key](https://console.groq.com/keys) in the sidebar. Local Ollama models are only available when you run the app yourself.

A single chat page built with [LangChain](https://www.langchain.com/) and [Streamlit](https://streamlit.io/). There is **no model to choose**: the chatbot asks several hosted providers in turn (Groq, OpenRouter, Gemini, Cloudflare Workers AI) and moves on to the next one at once when a provider fails or is rate limited. A local Ollama model is used when there is one.

## What it does

One conversation, with the sources you turn on in the sidebar:

- **Chat**: talks to the model and remembers the conversation (kept per browser session, not shared between users). "Stop" under an answer that is being written ends it and keeps what was written (marked as stopped, and part of what the model remembers); so does a new question typed meanwhile. "New conversation" starts afresh.
- **Search the web**: looks the question up on DuckDuckGo and answers from what it finds.
- **Upload PDF files**: ask questions about your documents.
- **Add a website**: the page's text is read and searched (through r.jina.ai). Type the address and press Enter, or the button.

The page starts with four example questions to click (they change with the sources that are on), and a line under the title says which sources the next answer will use (the sidebar is hidden on a phone). A PDF with no text, such as a scan, or a website that cannot be read is reported in the sidebar and not counted (for a website, a "Read the sources again" button tries it once more). Under every answer there are 👍/👎 buttons: the rating is written to the app's log (with the first 80 characters of the question and who answered, so the owner can read it in the logs of the hosting) and added to the downloaded chat. Ratings are not kept anywhere else (there is no database).

Passages from the sources are numbered in the prompt, the model cites them as [1], [2], and the answer shows each one under it (file and page, or the address) so you can check it. A follow-up such as "and its price?" is first rewritten into a standalone query, so the search finds the right passages. The sources are searched before every answer (no agent deciding whether to use them), which keeps the answers predictable on any of the providers.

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

### Embedding model of the uploaded files

Uploaded PDFs are searched with a local [fastembed](https://github.com/qdrant/fastembed) embedding model: `BAAI/bge-small-en-v1.5` unless `EMBEDDING_MODEL` is set (an environment variable or a secret, like the keys; restart the app after changing it). It is English-only; for documents or questions in other languages, [`evaluation/README.md`](evaluation/README.md) lists the multilingual models the app can use and a tool that measures, on your own PDFs, whether one of them finds the right passages better. Models that need a prefix on queries and passages get it from the app, and a model it cannot use correctly, or cannot load, is named in the log and the default is used.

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

## Keeping the hosted app awake

Streamlit Community Cloud puts an app to sleep after 12 hours without a visitor, and the next visitor has to click "Yes, get this app back up!". The `keep-awake` workflow (`.github/workflows/keep-awake.yml`) opens the app in a headless browser every 3 hours with `tools/keep_awake.py` and clicks that button if the sleep screen is showing. A plain HTTP request is not enough: only a browser session counts as a visit.

- It visits `https://congduytran12-langchain-chatbots.streamlit.app`; set the repository variable `APP_URL` to use another address.
- If the app is not up after 4 minutes the run fails (GitHub can email you about failed runs, depending on your notification settings), and a screenshot of what the browser saw is attached to the run.
- GitHub switches scheduled workflows off after 60 days without a commit to the repository; push a commit or re-enable the workflow in the Actions tab.
- To run it yourself: `pip install playwright && playwright install chromium && python tools/keep_awake.py <app url>`.

## Tests

```shell
pip install -r requirements-dev.txt
python -m pytest
```

The tests do not need Ollama or a key: they check that the page loads (with providers, with only Ollama, and with neither), the provider failover against a local fake server (429, errors, empty and broken answers, streaming), the single page end to end with that server (conversation memory, web search, websites, a failing provider, the example questions, the line of sources, PDFs without text, the 👍/👎 ratings, an answer stopped half way), the passages and prompt, the reasoning filter and the PDF loading. The tests of `tools/keep_awake.py` run against a local imitation of the sleep page and need Playwright and a browser (`pip install playwright && playwright install chromium`, or set `CHROME_PATH`); they are skipped without them. `tests/test_live.py` talks to a real model and is skipped unless one is available:

```shell
GROQ_API_KEY=gsk_... python -m pytest tests/test_live.py -v   # Groq (GROQ_TEST_MODEL picks the model); the other providers' keys run the failover test too
ollama pull llama3.2:3b && python -m pytest tests/test_live.py -v   # local Ollama
```

It checks a plain reply, token streaming and, with Groq, a document question answered through the real embeddings and model.

The tests of `tools/rag_eval.py` (below) need no key or download: they use a hashing embedder and PDFs made by the test itself.

## Measuring the search of the PDFs

`tools/rag_eval.py` takes questions you write about your own PDFs and tells how often each way of searching puts the passage with the answer among the first 1, 4 and 10 results, with intervals that show how much 40 to 50 questions can tell. It reads and cuts the PDFs with the app's own code and calls the app's own search, and it can compare embedding models, keyword search, a hybrid of both and a reranker, and (optionally) check the answers a model gives from the passages against them. `python -m tools.rag_eval run evaluation/gold.example.jsonl --docs evaluation/example` shows the commands on a synthetic example. No results are published here, since they depend on your PDFs: how to write the questions and read the report is in [`evaluation/README.md`](evaluation/README.md).

## Project layout

```
app.py                    the chat page
assistant.py              gathers passages from the sources and builds the prompt
providers.py              the failover chat model (Groq, OpenRouter, Gemini, Cloudflare)
utils.py                  which providers to use, chat history, embeddings
streaming.py              streams tokens to the page
tools/keep_awake.py       wakes the hosted app when it has gone to sleep (used by the keep-awake workflow)
tools/rag_eval.py         measures how well the search of the uploaded PDFs finds the answering passage
evaluation/               how to use that tool, and a synthetic example (handbook.pdf and gold.example.jsonl)
tests/                    pytest
Dockerfile, docker-compose.yml
```

# Measuring how well the chat finds the right passage

The chat answers a question about your PDFs from the few passages its search hands to the model. If the passage that holds the answer is not among them, no model can answer correctly, and a weak one will make something up. `tools/rag_eval.py` measures that search, so a change (another embedding model, keyword search, a reranker) can be judged on numbers instead of impressions.

It reads the PDFs and cuts them into chunks with the app's own code, and the search it calls `mmr` is the app's own call, so those numbers describe what the app does today. It calls no language model unless you ask for `--judge`.

**This repository holds no results.** The measurement has to be made on your own PDFs and your own questions, and it has not been run on any real PDF yet. The synthetic example below only shows that the commands work.

Run everything from the repository root (`pip install -r requirements.txt` first). The first run of a model downloads it from Hugging Face, so it needs the internet. A PDF that is damaged or protected by a password stops the command with its name (the app skips such a file and says so in the sidebar); open it, save a copy without the password or remove it from the folder.

## 1. Write the gold set

Take 2 or 3 PDFs of the kind your users upload, and write 40 to 50 questions about them (with fewer than 30 the intervals are so wide that only huge differences show). Put one JSON object per line in `evaluation/gold.jsonl`:

```json
{"id": "q07", "question": "How cold must the fridge stay?", "answer": "At or below five degrees Celsius.", "file": "handbook.pdf", "evidence": ["stay at or below five degrees celsius"], "language": "en"}
```

| Field | Meaning |
| --- | --- |
| `id` | a label, unique in the file, shown in the report |
| `question` | the question as a user would type it |
| `answer` | the right answer in your own words (the judge compares with it, and you do when you read the misses) |
| `file` | the PDF's file name, as it is in the folder you give to `--docs` |
| `evidence` | one or more phrases copied from the PDF; a passage answers the question when it contains **any** of them |
| `page` | optional: the page (the first is 1) the evidence is on, for text that is repeated |
| `language` | optional: the language of the question, for example `"vi"` or `"en"`; the report then has a table per language |

**Choosing the evidence.** `python -m tools.rag_eval extract handbook.pdf --page 4` prints the chunks of that page as the app cuts them. Copy a phrase of four or more words from the sentence that holds the answer. Capital letters, line breaks and the number of spaces do not matter, and accents and ligatures are compared in their composed (NFKC) form, so a phrase copied from the PDF matches. A chunk is up to 1,000 characters long and the model is given at most 1,000 characters of it, so keep the phrase inside one paragraph.

**Writing fair questions.**

- Ask the way a user would, not by copying the PDF's sentence. A question that repeats the document's words is easy for keyword search and flatters it.
- Mix the kinds: a number, a name, a how-to, a yes/no. Include the kinds your users really ask, and some whose answer sits in a table or a list if your PDFs have them.
- If your users ask in Vietnamese about English PDFs (or the other way round), include those questions and set `language`. That is where an English-only embedding model is expected to fail and a multilingual one to help, and the by-language table shows it.
- Write the questions before you look at any result, and do not change them afterwards to make a search look better.

Then check the file against the PDFs:

```shell
python -m tools.rag_eval check evaluation/gold.jsonl --docs evaluation/pdfs
```

Every evidence phrase must be inside one chunk the app makes. Otherwise that question would be scored as a miss whatever the search does, so `run` refuses to start until `check` passes. Warnings (a phrase under 15 characters, or one that is in four or more chunks of its file) do not stop a run, but they mean a chunk that does not answer may be counted as a hit.

`evaluation/gold.jsonl`, `evaluation/pdfs/` and `evaluation/results/` are in `.gitignore`: your PDFs and questions may not be yours to publish.

## 2. Run it

```shell
python -m tools.rag_eval run evaluation/gold.jsonl --docs evaluation/pdfs \
    --markdown evaluation/results/report.md --json evaluation/results/results.json
```

The folder of `--markdown` and `--json` is made when it is not there (a fresh checkout has no `evaluation/results/`), and a path that cannot be used (it names a folder, or its folder cannot be made) is refused before the run starts, not after it. A report is written whole or not at all, so a run that is stopped, or two runs that write the same file, never leave half a report; the report that was there stays until the new one is complete.

It searches in these ways and scores each:

| Search | What it is |
| --- | --- |
| `mmr` | what the app does: the 10 chunks closest to the question, of which 4 are chosen so that they are not near copies of each other |
| `dense` | the same embeddings, the closest chunks in order, without that choice |
| `bm25` | words only: chunks that share words with the question, rarer words counting more |
| `hybrid` | `dense` and `bm25` merged by reciprocal rank fusion |
| `hybrid+rerank` | the first 20 of `hybrid`, re-sorted by a cross-encoder (only with `--reranker`) |

To compare embedding models and add a reranker, repeat `--embedding-model`:

```shell
python -m tools.rag_eval run evaluation/gold.jsonl --docs evaluation/pdfs \
    --embedding-model BAAI/bge-small-en-v1.5 \
    --embedding-model intfloat/multilingual-e5-large \
    --reranker BAAI/bge-reranker-v2-m3-int8
```

The models are loaded and scored one after the other, and each is released before the next is loaded, so the run needs the memory of the largest model and not of all of them together. The models must be ones fastembed lists, and the tool refuses one that needs query and passage prefixes it does not add (see "Using a result in the app"). `--reranker` takes a fastembed cross-encoder. `BAAI/bge-reranker-v2-m3-int8` (0.57 GB, Apache-2.0) is the INT8 build of a multilingual one; `jinaai/jina-reranker-v2-base-multilingual` (1.11 GB) is licensed CC-BY-NC-4.0, which excludes commercial use.

**Try it first on the synthetic example** (an invented cafe's handbook of 4 pages, with 12 English questions and 4 Vietnamese ones about the same pages):

```shell
python -m tools.rag_eval run evaluation/gold.example.jsonl --docs evaluation/example
```

It has only 4 chunks, so the model is given every one of them and `hit@4` is always 100%. Use it to see that the commands work and what the report looks like, not to learn anything about a search.

## 3. Read the report

- `hit@k` is the share of questions for which a chunk that answers is among the first k results. **`hit@4` is the number that matters for the app**, which gives the model its first 4. `MRR@10` is the mean of 1/rank of the first answering chunk (0 when it is not in the first 10).
- The figures in brackets are 95% bootstrap intervals over the questions (2,000 resamples, a fixed seed, so a run can be repeated). With 50 questions an interval of about 13 points either side of a hit rate of 60 to 70% is normal: two searches whose intervals overlap are not shown to differ.
- **`hit@4 vs mmr`** is the difference to the app's search on the *same* questions, with its own interval. It is narrower than the intervals of the two searches because the questions are the same. If it contains 0, these questions cannot tell the two searches apart.
- An interval such as `[100–100]` only says that every question was found. The true rate can still be lower: when n questions are all found, a 95% bound for the share that would be missed is about 3/n.
- `ms` is the time of the search itself on the machine that ran the report; the first line of each table says how long embedding the chunks and one question took (the model's own time, with loading or downloading the model, and building the search structures, left out). Both matter: the app embeds every PDF in memory each time the uploaded files change, so a model that is slow or large makes each upload slower.
- The last line of each table lists the questions the app's search does not give the model. Read them: open the page with `extract` and see why. Wording that shares nothing with the PDF, a table that was cut into pieces, or a phrase that appears on several pages are different problems with different remedies (`CHUNK_SIZE` and `CHUNK_OVERLAP` in `assistant.py` are the knobs for the cutting).

**Decide the rule before you run.** For example: switch only if the interval of `hit@4 vs mmr` lies above 0 and the cost in memory, start-up and upload time is acceptable; a tie goes to the simpler one. A rule fixed afterwards bends towards the result.

What the numbers are not: a ranking of the models in general. They describe these PDFs and these questions.

## 4. Faithfulness of the answers (optional)

`--judge SEARCH` (repeatable) goes one step further for the searches you name:

```shell
python -m tools.rag_eval run evaluation/gold.jsonl --docs evaluation/pdfs \
    --judge mmr --judge hybrid --judge-limit 30 --judge-pause 2 --json evaluation/results/results.json
```

For each question a model answers with the app's own prompt from the first 4 passages of that search; then a second call lists the claims of the answer and marks which of them the passages support. The report gives the mean share of supported claims (faithfulness) and the share of answers that give the facts of your gold `answer`. It uses the hosted providers configured like the app's (`GROQ_API_KEY` and the others, in the environment or in `.streamlit/secrets.toml`), and the first `--embedding-model`.

- It costs two calls per question per search. `--judge-limit` keeps the first N questions and `--judge-pause` waits between questions, for the free tiers' rate limits. A question whose calls fail is counted as failed and the run goes on.
- The judge is a model too, and may be of the same family as the one that answered. Compare the rows with each other, not with an absolute standard, and read 10 or 15 of the verdicts in `results.json` (every answer and its claims are there) before trusting the numbers.
- An answer that says it does not know has no claims; it is counted apart, and it lowers "matches reference", which is how an answer built on the wrong passages shows.

## 5. Using a result in the app

**Embedding model.** The app reads `EMBEDDING_MODEL` (an environment variable or a secret, like the keys; on Streamlit Community Cloud in the app's Settings > Secrets) and uses `BAAI/bge-small-en-v1.5` when it is not set. The model is loaded once, when the first files or websites are read, so restart the app after changing it. There is no saved index to rebuild: the app embeds the uploaded files in memory. A model the app cannot use correctly, or cannot load (its download fails, or there is too little memory for it), is named in the log and the default is used instead, until the app restarts.

These are the fastembed 0.10.0 models the app can use and that are not English-only, with the size, languages and licence fastembed lists for them:

| Model | Size | Languages | Licence | Note |
| --- | --- | --- | --- | --- |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 0.22 GB | about 50 | Apache-2.0 | reads only the first 128 tokens of a passage, and a 1,000-character chunk is usually longer |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 1.0 GB | about 50 | Apache-2.0 | 512 tokens |
| `intfloat/multilingual-e5-large` | 2.24 GB | about 100 | MIT | the app adds the `query: ` and `passage: ` its card requires |
| `google/embeddinggemma-300m` | 1.24 GB | multilingual | `gemma` (Google's Gemma terms) | the app adds the query and document prompts of its card |
| `Qwen/Qwen3-Embedding-0.6B` | 2.38 GB (`-Q`, int8: 1.12 GB, needs onnxruntime 1.23 or later) | multilingual | Apache-2.0 | the app adds the instruction its card gives for queries |
| `minishlab/potion-multilingual-128M` | 0.512 GB | multilingual | MIT | |
| `jinaai/jina-embeddings-v3` | 2.29 GB | about 100 | CC-BY-NC-4.0 (no commercial use) | reads queries and passages with the two tasks made for them |

Whether one of them handles Vietnamese well is what your `"language": "vi"` questions measure; nothing here says it without that. A bigger model needs more memory as well as time. Streamlit Community Cloud limits the memory of an app (its documentation has the current limit), so measure the app's peak memory with the model before deploying it there.

**Hybrid search and reranking** are not in the app; only this tool implements them. If a run shows a clear gain, adding one to `assistant.search_knowledge` is a separate change, which this tool will then measure as the new `mmr`.

## Limits

- PDFs only. Websites go through the same store in the app, but this tool does not read them.
- A passage counts when it contains one of your phrases. A passage that holds the answer in other words does not count, so look at the misses by hand before concluding that a search failed.
- A gold set of 50 questions written by one person cannot show how the app does on questions nobody thought of.
- The `ms` columns come from one machine and one run; use them to compare searches in the same report, not as a promise.

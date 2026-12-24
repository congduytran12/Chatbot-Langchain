"""Measure how well the chat finds the passage that answers a question about the uploaded PDFs.

The model can only answer from the passages it is given, so the search that picks them sets the quality of every answer
about a document. This tool takes a gold set (questions about your own PDFs, each with a phrase of the passage that
answers it) and counts, for each way of searching, how often that passage is among the first 1, 4 and 10 results.

    python -m tools.rag_eval extract report.pdf --page 3        # the chunks of a PDF, to write questions from
    python -m tools.rag_eval check gold.jsonl --docs pdfs/      # is every phrase inside a chunk the app makes?
    python -m tools.rag_eval run gold.jsonl --docs pdfs/ --markdown report.md

The PDFs are read and cut with the app's own code, and `mmr` is searched with the app's own call, so its numbers describe
the app. The other ways of searching are what could replace it: `dense` (the same embeddings without the diversity step),
`bm25` (words only), `hybrid` (both, fused by reciprocal rank) and, with --reranker, `hybrid+rerank`. Several embedding
models can be compared in one run (--embedding-model, repeated). --judge also lets a model answer from the passages
and another call check the answer against them (faithfulness).

Run it from the repository root. See evaluation/README.md for writing the gold set and reading the result.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
import uuid
from collections import Counter, defaultdict

import numpy as np
import requests
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from pypdf.errors import FileNotDecryptedError

import assistant
import providers
import utils

STRATEGIES = ("dense", "mmr", "bm25", "hybrid", "hybrid+rerank")
BASELINE = "mmr"  # what the app does today
CUTOFFS = (1, 4, 10)
DEPTH = max(CUTOFFS)  # how many results of each search are looked at
FUSION_DEPTH = 50  # how many results of each search the fusion starts from
RRF_K = 60  # reciprocal rank fusion: a result at rank r adds 1 / (RRF_K + r)
RERANK_DEPTH = 20  # how many of the fused results the reranker sorts
RESAMPLES = 2000
MIN_QUESTIONS = 30  # below this the intervals are too wide to separate anything but large differences
SHORT_PHRASE = 15  # characters; a shorter evidence phrase may match passages that do not answer the question
COMMON_PHRASE = 4  # chunks of one file; a phrase in more of them is probably not specific to one answer

JUDGE_SYSTEM = (
    "You check an answer against numbered source passages and a reference answer. The texts can be in any language. "
    "Reply with one JSON object and nothing else: "
    '{"claims": [{"claim": "<one fact the answer states>", "supported": true or false}], '
    '"matches_reference": true or false}. '
    "List every separate fact the answer states (at most 12). A claim is supported only when the passages say it or "
    "plainly imply it; knowledge from outside the passages does not count, even when it is true. "
    "matches_reference is true when the answer gives the facts of the reference answer, and false when it contradicts "
    "them, leaves them out or says it does not know.")


class GoldError(ValueError):
    """The gold file is not usable; the message lists every problem found."""


# ---- text ------------------------------------------------------------------------------------------------------

def normalise(text):
    """Text as it is compared: composed Unicode (so ligatures and accents match), no soft hyphens or zero-width
    characters, one space between words, lower case."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u00ad\u200b\u200c\u200d\ufeff]", "", text)
    return " ".join(text.split()).casefold()


def tokens(text):
    return re.findall(r"\w+", normalise(text))


def source_name(doc):
    return os.path.basename(str(doc.metadata.get("source", "")))


def page_of(doc):
    """The page as the app shows it (the first is 1), or None for a website."""
    return int(doc.metadata["page"]) + 1 if "page" in doc.metadata else None


def passage_text(doc):
    """What the model is given of a chunk."""
    return assistant.document_passage(doc)["text"]


# ---- the gold set ----------------------------------------------------------------------------------------------

def load_gold(path):
    """The questions of a JSON Lines file. Each line: id, question, answer, file (the PDF's name), evidence (a list of
    phrases, of which one must be in the passage that answers), and optionally page (1-based) and language."""
    rows, problems, seen = [], [], set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            where = "line %d" % number
            before = len(problems)
            try:
                row = json.loads(line)
            except ValueError as error:
                problems.append("%s: not valid JSON (%s)" % (where, error))
                continue
            if not isinstance(row, dict):
                problems.append("%s: each line must be a JSON object" % where)
                continue
            for field in ("id", "question", "answer", "file"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    problems.append("%s: \"%s\" must be a non-empty string" % (where, field))
            evidence = row.get("evidence")
            if (not isinstance(evidence, list) or not evidence
                    or any(not isinstance(e, str) or not normalise(e) for e in evidence)):
                problems.append("%s: \"evidence\" must be a list of one or more non-empty phrases" % where)
            page = row.get("page")
            if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
                problems.append("%s: \"page\" must be a whole number from 1" % where)
            if "language" in row and not isinstance(row["language"], str):
                problems.append("%s: \"language\" must be a string" % where)
            if isinstance(row.get("id"), str):
                if row["id"] in seen:
                    problems.append("%s: the id %s is used twice" % (where, row["id"]))
                seen.add(row["id"])
            if len(problems) == before:
                row["_norm"] = [normalise(e) for e in evidence]
                rows.append(row)
    if problems:
        raise GoldError("\n".join(problems))
    if not rows:
        raise GoldError("The gold file has no questions")
    return rows


def is_relevant(question, doc):
    """Whether a chunk answers the question: it is of the right file (and page), and holds an evidence phrase."""
    if source_name(doc) != question["file"]:
        return False
    if question.get("page") and page_of(doc) != question["page"]:
        return False
    text = normalise(passage_text(doc))
    return any(phrase in text for phrase in question["_norm"])


def first_relevant_rank(question, docs):
    """The place (the first is 1) of the first chunk that answers the question, or None."""
    for rank, doc in enumerate(docs, 1):
        if is_relevant(question, doc):
            return rank
    return None


# ---- the PDFs --------------------------------------------------------------------------------------------------

class Upload:
    """A file on disk as utils.load_pdf_documents reads an upload."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        self.path = path

    def getvalue(self):
        with open(self.path, "rb") as handle:
            return handle.read()


class Corpus:
    """PDF pages (docs) and the chunks the app makes of them."""

    def __init__(self, docs):
        self.docs = docs
        self.chunks = assistant.split_documents(docs)
        self.normalised = [normalise(passage_text(chunk)) for chunk in self.chunks]

    def summary(self):
        """{file name: {"pages": n, "chunks": n}}"""
        result = {}
        for doc in self.docs:
            result.setdefault(source_name(doc), {"pages": 0, "chunks": 0})["pages"] += 1
        for chunk in self.chunks:
            result[source_name(chunk)]["chunks"] += 1
        return result


def find_pdfs(paths):
    found = []
    for path in paths:
        if os.path.isdir(path):
            found += sorted(os.path.join(path, name) for name in os.listdir(path) if name.lower().endswith(".pdf"))
        elif os.path.isfile(path):
            found.append(path)
        else:
            raise FileNotFoundError("%s is not a file or a folder" % path)
    if not found:
        raise ValueError("No PDF found in %s" % ", ".join(paths))
    names = [os.path.basename(path) for path in found]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError("Two PDFs are named %s; the gold set names files, so rename one" % ", ".join(twice))
    return found


def read_pdf(path):
    """The pages of one PDF, read as the app reads an upload. A file that cannot be read (damaged, or protected by a
    password) is named in the error, which the commands report: it does not end in a traceback."""
    try:
        return utils.load_pdf_documents([Upload(path)])
    except Exception as error:  # pypdf has several errors for a damaged file, and the loader may add its own
        name = os.path.basename(path)
        if isinstance(error, FileNotDecryptedError):
            raise ValueError("%s is protected by a password; save a copy without it" % name) from error
        raise ValueError("%s could not be read as a PDF (%s: %s)" % (name, type(error).__name__, error)) from error


def load_corpus(paths):
    docs = []
    for path in find_pdfs(paths):
        docs.extend(read_pdf(path))
    corpus = Corpus(docs)
    if not corpus.chunks:
        raise ValueError("The PDFs have no text (scanned PDFs are not supported)")
    return corpus


def check_gold(gold, corpus):
    """(problems, warnings): problems are evidence the app's chunks cannot contain (the run would score them as misses),
    warnings are phrases likely to match passages that do not answer the question."""
    problems, warnings = [], []
    summary = corpus.summary()
    pages = defaultdict(list)  # (file, page) -> normalised text of the page
    for doc in corpus.docs:
        pages[(source_name(doc), page_of(doc))].append(normalise(doc.page_content))
    for question in gold:
        name, page = question["file"], question.get("page")
        if name not in summary:
            problems.append("%s: the file %s is not among the PDFs read (%s)" % (question["id"], name, ", ".join(summary)))
            continue
        if page and (name, page) not in pages:
            problems.append("%s: %s has no page %d" % (question["id"], name, page))
            continue
        here = [text for chunk, text in zip(corpus.chunks, corpus.normalised)
                if source_name(chunk) == name and (not page or page_of(chunk) == page)]
        where = "%s%s" % (name, " page %d" % page if page else "")
        for phrase, norm in zip(question["evidence"], question["_norm"]):
            holding = sum(norm in text for text in here)
            if holding:
                if len(norm) < SHORT_PHRASE:
                    warnings.append("%s: \"%s\" is very short and may match chunks that do not answer"
                                    % (question["id"], phrase))
                if holding >= COMMON_PHRASE:
                    warnings.append("%s: \"%s\" is in %d chunks of %s, so it may match chunks that do not answer"
                                    % (question["id"], phrase, holding, where))
            elif any(norm in text for (file, number), texts in pages.items() if file == name
                     and (not page or number == page) for text in texts):
                problems.append("%s: \"%s\" is on a page of %s but runs over the border of a chunk (or past the %d "
                                "characters the model is given); use a shorter phrase"
                                % (question["id"], phrase, where, assistant.PASSAGE_CHARS))
            else:
                problems.append("%s: \"%s\" is not in %s (compared in lower case, with white space joined)"
                                % (question["id"], phrase, where))
    return problems, warnings


# ---- the ways of searching -------------------------------------------------------------------------------------

class CachedEmbeddings(Embeddings):
    """An embedding model that embeds a text once however often it is asked for (passages and queries apart, since
    some models treat them differently). `passage_seconds` is the time the model itself spent on passages: the cache
    hides the calls, and building a store or an index around them takes time that is not the model's."""

    def __init__(self, inner):
        self.inner = inner
        self.passages = {}
        self.queries = {}
        self.passage_seconds = 0.0

    def embed_documents(self, texts):
        missing = [text for text in dict.fromkeys(texts) if text not in self.passages]
        if missing:
            started = time.perf_counter()
            vectors = self.inner.embed_documents(missing)
            self.passage_seconds += time.perf_counter() - started
            self.passages.update(zip(missing, vectors))
        return [self.passages[text] for text in texts]

    def embed_query(self, text):
        if text not in self.queries:
            self.queries[text] = self.inner.embed_query(text)
        return self.queries[text]


class BM25:
    """Okapi BM25 over lists of tokens."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.length = np.array([len(tokens_) for tokens_ in documents], dtype=float)
        self.average = float(self.length.mean()) if len(documents) else 0.0
        self.postings = defaultdict(list)  # token -> [(document, how often it occurs there)]
        for index, tokens_ in enumerate(documents):
            for token, count in Counter(tokens_).items():
                self.postings[token].append((index, count))
        count = len(documents)
        self.idf = {token: math.log(1 + (count - len(found) + 0.5) / (len(found) + 0.5))
                    for token, found in self.postings.items()}

    def scores(self, query_tokens):
        scores = np.zeros(len(self.length))
        for token in set(query_tokens):
            for index, count in self.postings.get(token, ()):
                norm = 1 - self.b + self.b * self.length[index] / self.average
                scores[index] += self.idf[token] * count * (self.k1 + 1) / (count + self.k1 * norm)
        return scores


def rrf(rankings, k=RRF_K):
    """Reciprocal rank fusion: the items of several rankings, best first. An item in two lists beats one in a single
    list at the same places; ties go to the one seen first."""
    score, first = defaultdict(float), {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            score[item] += 1.0 / (k + rank)
            first.setdefault(item, len(first))
    return sorted(score, key=lambda item: (-score[item], first[item]))


class Retriever:
    """The ways of searching one corpus with one embedding model. rank(strategy, query) returns the chunks, best first."""

    def __init__(self, corpus, embeddings, reranker=None, rerank_depth=RERANK_DEPTH):
        self.chunks = corpus.chunks
        self.embeddings = CachedEmbeddings(embeddings)
        self.reranker = reranker  # reranker(query, texts) -> a score for each text
        self.rerank_depth = rerank_depth
        self.texts = [passage_text(chunk) for chunk in self.chunks]
        self.store = assistant.build_knowledge(corpus.docs, self.embeddings)  # the app's own store
        vectors = np.asarray(self.embeddings.embed_documents([chunk.page_content for chunk in self.chunks]),
                             dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.matrix = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        self.bm25 = BM25([tokens(text) for text in self.texts])

    def dense_order(self, query):
        """Chunk numbers by cosine similarity to the query, best first (as the store's similarity search sorts them)."""
        vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(vector)
        similarity = self.matrix @ (vector / norm) if norm > 0 else np.zeros(len(self.chunks))
        return [int(i) for i in np.argsort(-similarity, kind="stable")]

    def bm25_order(self, query):
        """Chunk numbers that share a word with the query, best first."""
        scores = self.bm25.scores(tokens(query))
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def rank(self, strategy, query, depth=DEPTH):
        if strategy == "mmr":  # the call of assistant.search_knowledge, for `depth` results
            return self.store.max_marginal_relevance_search(query, k=depth, fetch_k=assistant.FETCH_PASSAGES)
        if strategy == "dense":
            order = self.dense_order(query)
        elif strategy == "bm25":
            order = self.bm25_order(query)
        elif strategy in ("hybrid", "hybrid+rerank"):
            order = rrf([self.dense_order(query)[:FUSION_DEPTH], self.bm25_order(query)[:FUSION_DEPTH]])
            if strategy == "hybrid+rerank":
                if self.reranker is None:
                    raise ValueError("hybrid+rerank needs a reranker")
                head = order[:max(self.rerank_depth, depth)]
                scores = np.asarray(self.reranker(query, [self.texts[i] for i in head]), dtype=float)
                order = [head[j] for j in np.argsort(-scores, kind="stable")]
        else:
            raise ValueError("Unknown strategy %s" % strategy)
        return [self.chunks[i] for i in order[:depth]]


# ---- scoring ---------------------------------------------------------------------------------------------------

def metric_arrays(ranks):
    """{metric: one value for each question} from the rank of the first right chunk of each question (None: not found)."""
    arrays = {"hit@%d" % k: np.array([1.0 if r is not None and r <= k else 0.0 for r in ranks]) for k in CUTOFFS}
    arrays["mrr"] = np.array([1.0 / r if r is not None else 0.0 for r in ranks])
    return arrays


def bootstrap_indices(count, resamples, seed):
    return np.random.default_rng(seed).integers(0, count, size=(resamples, count))


def interval(values, indices):
    """The 95% bootstrap interval of the mean of `values`, over the resamples `indices` (rows of question numbers)."""
    low, high = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarise(arrays, indices):
    return {name: {"mean": float(values.mean()), "ci": interval(values, indices)} for name, values in arrays.items()}


def compare(arrays, base, indices):
    """The mean difference to `base` on each metric, with its interval over the same resamples (paired)."""
    return {name: {"diff": float((arrays[name] - base[name]).mean()), "ci": interval(arrays[name] - base[name], indices)}
            for name in arrays}


def run_evaluation(gold, corpus, embedders, reranker=None, rerank_depth=RERANK_DEPTH, resamples=RESAMPLES, seed=0,
                   progress=None):
    """Score every way of searching with every embedding model (embedders: {name: Embeddings}).

    The models are used one after the other: an embedder that has load() is loaded before its chunks are embedded (the
    time of loading, or downloading, is not the time of embedding), and one that has release() is released when it has
    been scored, so that comparing several large models needs the memory of one.

    Returns (report, ranked): the report is plain data (JSON-ready); ranked[model][strategy] is, for each question, the
    chunks found (best first), for the judge."""
    strategies = [s for s in STRATEGIES if reranker is not None or s != "hybrid+rerank"]
    indices = bootstrap_indices(len(gold), resamples, seed)
    languages = sorted({q.get("language", "") for q in gold})
    report = {"questions": len(gold), "files": corpus.summary(), "chunks": len(corpus.chunks),
              "chunk_size": assistant.CHUNK_SIZE, "chunk_overlap": assistant.CHUNK_OVERLAP,
              "passages_given": assistant.KNOWLEDGE_PASSAGES, "baseline": BASELINE, "strategies": strategies,
              "resamples": resamples, "seed": seed, "rerank_depth": rerank_depth if reranker else None, "models": {},
              "timing": {}}
    ranked = {}
    for name, embeddings in embedders.items():
        load = getattr(embeddings, "load", None)
        if load:
            if progress:
                progress("Loading %s" % name)
            load()
        if progress:
            progress("Embedding %d chunks with %s" % (len(corpus.chunks), name))
        retriever = Retriever(corpus, embeddings, reranker, rerank_depth)
        timing = {"chunks_seconds": retriever.embeddings.passage_seconds}  # the model's time, not that of the stores
        started = time.perf_counter()
        for question in gold:  # so that the searches below are timed without it
            retriever.embeddings.embed_query(question["question"])
        timing["query_ms"] = (time.perf_counter() - started) / len(gold) * 1000
        ranked[name], arrays, model = {}, {}, {}
        for strategy in strategies:
            if progress:
                progress("Searching with %s / %s" % (name, strategy))
            started = time.perf_counter()
            ranked[name][strategy] = [retriever.rank(strategy, q["question"]) for q in gold]
            search_ms = (time.perf_counter() - started) / len(gold) * 1000
            ranks = [first_relevant_rank(q, docs) for q, docs in zip(gold, ranked[name][strategy])]
            arrays[strategy] = metric_arrays(ranks)
            model[strategy] = {"scores": summarise(arrays[strategy], indices), "search_ms": search_ms,
                               "ranks": {q["id"]: rank for q, rank in zip(gold, ranks)},
                               "by_language": {}}
            for language in languages:
                rows = [i for i, q in enumerate(gold) if q.get("language", "") == language]
                model[strategy]["by_language"][language] = {
                    "questions": len(rows), **{m: float(arrays[strategy][m][rows].mean()) for m in ("hit@4", "mrr")}}
        for strategy in strategies:
            model[strategy]["vs_baseline"] = compare(arrays[strategy], arrays[BASELINE], indices)
        report["models"][name] = model
        report["timing"][name] = timing
        del retriever  # only data is kept from a model (the report and the chunks found), never the model itself
        release = getattr(embeddings, "release", None)
        if release:
            release()
    return report, ranked


# ---- answers and faithfulness ----------------------------------------------------------------------------------

def message_text(message):
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


def judge_messages(question, passages, answer):
    sources = "\n\n".join("[%d] %s\n%s" % (i, p["label"], p["text"]) for i, p in enumerate(passages, 1))
    return [SystemMessage(JUDGE_SYSTEM),
            HumanMessage("Question: %s\n\nReference answer: %s\n\nPassages:\n%s\n\nAnswer to check:\n%s"
                         % (question["question"], question["answer"], sources, answer))]


def parse_judgement(text):
    """{"claims": n, "supported": n, "matches_reference": bool} from the judge's reply, or None when it cannot be read."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list) or not isinstance(data.get("matches_reference"), bool):
        return None
    flags = [claim.get("supported") for claim in claims if isinstance(claim, dict)]
    if len(flags) != len(claims) or any(not isinstance(flag, bool) for flag in flags):
        return None
    return {"claims": len(flags), "supported": sum(flags), "matches_reference": data["matches_reference"]}


def answer_and_judge(gold, ranked, llm, limit=None, pause=0.0, progress=None):
    """For each question: the answer the app's prompt gets from the first passages found, and the judge's verdict on it.
    A question whose call fails keeps its error and the run goes on."""
    rows = []
    for number, (question, docs) in enumerate(list(zip(gold, ranked))[:limit], 1):
        passages = [assistant.document_passage(doc) for doc in docs[:assistant.KNOWLEDGE_PASSAGES]]
        row = {"id": question["id"], "passages": [p["label"] for p in passages]}
        try:
            reply = llm.invoke(assistant.build_messages([], question["question"], passages))
            row["answer"] = utils.strip_think(message_text(reply))
            verdict = llm.invoke(judge_messages(question, passages, row["answer"]))
            row["judgement"] = parse_judgement(message_text(verdict))
        except (providers.ProviderError, requests.RequestException) as error:
            row["error"] = str(error)
        rows.append(row)
        if progress:
            progress("Question %d/%d (%s)" % (number, min(limit or len(gold), len(gold)), question["id"]))
        if pause:
            time.sleep(pause)
    return rows


def summarise_judgements(rows, resamples=RESAMPLES, seed=0):
    judged = [row["judgement"] for row in rows if row.get("judgement")]
    with_claims = [j for j in judged if j["claims"]]
    result = {"questions": len(rows), "judged": len(judged), "unreadable_or_failed": len(rows) - len(judged),
              "without_claims": len(judged) - len(with_claims), "faithfulness": None, "matches_reference": None}
    for key, values in (("faithfulness", [j["supported"] / j["claims"] for j in with_claims]),
                        ("matches_reference", [1.0 if j["matches_reference"] else 0.0 for j in judged])):
        if values:
            array = np.array(values)
            result[key] = {"mean": float(array.mean()),
                           "ci": interval(array, bootstrap_indices(len(array), resamples, seed))}
    return result


# ---- the report ------------------------------------------------------------------------------------------------

def percent(entry):
    return "%d%% [%d–%d]" % (round(entry["mean"] * 100), round(entry["ci"][0] * 100), round(entry["ci"][1] * 100))


def signed(number):
    return "%+d" % number if number else "0"


def points(entry):
    return "%s pts [%s, %s]" % (signed(round(entry["diff"] * 100)), signed(round(entry["ci"][0] * 100)),
                                signed(round(entry["ci"][1] * 100)))


def render_markdown(report, judge=None):
    files = report["files"]
    lines = ["# Retrieval quality", "",
             "%d questions about %d PDF%s (%d chunks of up to %d characters, overlap %d); the model is given the first %d "
             "results. Intervals are 95%% bootstrap intervals over the questions (%d resamples, seed %d)." % (
                 report["questions"], len(files), "" if len(files) == 1 else "s", report["chunks"],
                 report["chunk_size"], report["chunk_overlap"], report["passages_given"], report["resamples"],
                 report["seed"]),
             "`hit@k` is the share of questions whose answering passage is among the first k results; `mmr` is the "
             "app's search today. \"vs mmr\" is the paired difference in `hit@4` on the same questions: an interval "
             "that contains 0 means this many questions cannot tell the two apart.", ""]
    if report["questions"] < MIN_QUESTIONS:
        lines += ["**Only %d questions: the intervals are wide; read differences of less than about 20 points as "
                  "noise.**" % report["questions"], ""]
    for model, strategies in report["models"].items():
        timing = report["timing"][model]
        lines += ["## %s" % model, "",
                  "Embedding the %d chunks took %.1f s and one question %.0f ms, on the machine that ran this; "
                  "`ms` below is the rest of a search (the model's own time to embed the question is not in it)." % (
                      report["chunks"], timing["chunks_seconds"], timing["query_ms"]), "",
                  "| Search | hit@1 | hit@4 | hit@10 | MRR@%d | hit@4 vs %s | ms |" % (DEPTH, report["baseline"]),
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for strategy in report["strategies"]:
            s = strategies[strategy]["scores"]
            versus = "(the app)" if strategy == report["baseline"] else points(strategies[strategy]["vs_baseline"]["hit@4"])
            lines.append("| %s | %s | %s | %s | %.2f [%.2f–%.2f] | %s | %.1f |" % (
                strategy, percent(s["hit@1"]), percent(s["hit@4"]), percent(s["hit@10"]), s["mrr"]["mean"],
                s["mrr"]["ci"][0], s["mrr"]["ci"][1], versus, strategies[strategy]["search_ms"]))
        by_language = strategies[report["baseline"]]["by_language"]
        if list(by_language) != [""]:  # the questions name a language
            lines += ["", "`hit@4` by the language of the question:", "",
                      "| Search | " + " | ".join("%s (n=%d)" % (lang or "not set", by_language[lang]["questions"])
                                                 for lang in by_language) + " |",
                      "| --- |" + " --- |" * len(by_language)]
            for strategy in report["strategies"]:
                lines.append("| %s | %s |" % (strategy, " | ".join(
                    "%d%%" % round(strategies[strategy]["by_language"][lang]["hit@4"] * 100) for lang in by_language)))
        if any(strategies[s]["scores"][m]["mean"] in (0.0, 1.0) for s in report["strategies"] for m in ("hit@1", "hit@4", "hit@10")):
            lines += ["", "An interval such as [100–100] only says that every question was found: with a sample this "
                          "small the true rate can still be lower (when n questions are all found, a 95% bound for "
                          "the share that would be missed is about 3/n)."]
        missed = strategies[report["baseline"]]["ranks"]
        lines += ["", "Questions whose passage the app's search does not give the model (not in its first %d): %s." % (
            report["passages_given"], ", ".join("%s (%s)" % (qid, "rank %d" % rank if rank else "not in the first %d" % DEPTH)
                                                for qid, rank in missed.items()
                                                if rank is None or rank > report["passages_given"]) or "none"), ""]
    if judge:
        lines += ["## Answers checked against their passages", "",
                  "Embedding model `%s`; a model answers with the app's prompt from the first %d results, then a second "
                  "call lists the claims of the answer and marks which the passages support. Faithfulness is the mean "
                  "share of supported claims; `matches reference` is the share of answers that give the facts of the "
                  "gold answer. The same model family may be judge and author, so compare the rows, not the "
                  "absolute numbers." % (judge["embedding_model"], report["passages_given"]), "",
                  "| Search | questions | faithfulness | matches reference | no claims | unreadable or failed |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for strategy, summary in judge["strategies"].items():
            lines.append("| %s | %d | %s | %s | %d | %d |" % (
                strategy, summary["questions"], percent(summary["faithfulness"]) if summary["faithfulness"] else "–",
                percent(summary["matches_reference"]) if summary["matches_reference"] else "–",
                summary["without_claims"], summary["unreadable_or_failed"]))
        lines.append("")
    return "\n".join(lines)


# ---- command line ----------------------------------------------------------------------------------------------

def make_embeddings(name):
    problem = utils.embedding_model_problem(name)
    if problem:
        raise ValueError("The embedding model %s cannot be used: %s" % (name, problem))
    return utils.FastEmbedEmbeddings(name)


def make_reranker(name):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    if name not in {m["model"] for m in TextCrossEncoder.list_supported_models()}:
        raise ValueError("fastembed does not list the reranker %s" % name)
    encoder = TextCrossEncoder(model_name=name)
    return lambda query, texts: list(encoder.rerank(query, texts))


def make_llm():
    configured = providers.configured(utils.setting)
    if not configured:
        raise ValueError("--judge needs a hosted provider: set GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY or "
                         "CLOUDFLARE_API_TOKEN with CLOUDFLARE_ACCOUNT_ID")
    return providers.FailoverChat(providers=configured)


def say(text):
    print(text, file=sys.stderr, flush=True)


def prepare_output(path):
    """Make the folder of a report file (evaluation/results/ is not in a fresh checkout, because it is in .gitignore),
    and refuse a path that cannot be a file now, before a run that can take an hour, and not when it has finished."""
    if os.path.isdir(path):
        raise ValueError("%s is a folder; give a file name" % path)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    except OSError as error:
        raise ValueError("Cannot write %s: %s" % (path, error.strerror or error)) from error


def write_report(path, text):
    """Write a report file whole or not at all: into a temporary file next to it, then moved over it in one step. A run
    that is stopped while it writes, or two runs that write the same path, cannot leave half a report or a mix of two
    (and the report that was there stays until the new one is complete)."""
    prepare_output(path)
    path = os.path.abspath(path)
    temporary = "%s.%s.tmp" % (path, uuid.uuid4().hex)
    try:
        with open(temporary, "x", encoding="utf-8") as handle:
            handle.write(text + "\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def command_extract(args):
    corpus = load_corpus([args.pdf])
    shown = 0
    for number, chunk in enumerate(corpus.chunks):
        if args.page and page_of(chunk) != args.page:
            continue
        shown += 1
        print("--- chunk %d, page %s, %d characters ---\n%s\n" % (number, page_of(chunk), len(chunk.page_content),
                                                                  chunk.page_content))
    if not shown:
        print("No chunk on page %s" % args.page, file=sys.stderr)
        return 1
    return 0


def command_check(args):
    gold, corpus = load_gold(args.gold), load_corpus(args.docs)
    problems, warnings = check_gold(gold, corpus)
    for line in warnings:
        print("warning: " + line)
    for line in problems:
        print("problem: " + line)
    if problems:
        print("%d problem%s: the questions above cannot be answered by any chunk the app makes." % (
            len(problems), "" if len(problems) == 1 else "s"))
        return 1
    print("OK: %d questions, %d files, %d chunks; every evidence phrase is inside a chunk." % (
        len(gold), len(corpus.summary()), len(corpus.chunks)))
    return 0


def command_run(args):
    gold, corpus = load_gold(args.gold), load_corpus(args.docs)
    problems, warnings = check_gold(gold, corpus)
    for line in warnings:
        say("warning: " + line)
    if problems:
        print("\n".join("problem: " + line for line in problems), file=sys.stderr)
        print("Fix the gold set first (python -m tools.rag_eval check ...): these questions would count as misses "
              "whatever the search does.", file=sys.stderr)
        return 1
    if len(gold) < MIN_QUESTIONS:
        say("warning: only %d questions; the intervals will be wide" % len(gold))
    for path in (args.markdown, args.json):
        if path:
            prepare_output(path)
    names = args.embedding_model or [utils.DEFAULT_EMBEDDING_MODEL]
    embedders = {name: make_embeddings(name) for name in names}
    reranker = make_reranker(args.reranker) if args.reranker else None
    if "hybrid+rerank" in (args.judge or []) and reranker is None:
        raise ValueError("--judge hybrid+rerank needs --reranker")
    llm = make_llm() if args.judge else None
    report, ranked = run_evaluation(gold, corpus, embedders, reranker, args.rerank_depth, args.resamples, args.seed, say)
    judge = None
    if args.judge:
        judge = {"embedding_model": names[0], "strategies": {}, "answers": {}}
        for strategy in args.judge:
            rows = answer_and_judge(gold, ranked[names[0]][strategy], llm, args.judge_limit, args.judge_pause, say)
            judge["answers"][strategy] = rows
            judge["strategies"][strategy] = summarise_judgements(rows, args.resamples, args.seed)
        report["judge"] = judge
    markdown = render_markdown(report, judge)
    print(markdown)
    for path, text in ((args.markdown, markdown), (args.json, json.dumps(report, indent=2, ensure_ascii=False))):
        if path:
            write_report(path, text)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m tools.rag_eval", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="print the chunks of a PDF as the app makes them")
    extract.add_argument("pdf")
    extract.add_argument("--page", type=int, help="only the chunks of this page (the first is 1)")

    check = commands.add_parser("check", help="check that every evidence phrase of a gold file is inside a chunk")
    check.add_argument("gold")
    check.add_argument("--docs", nargs="+", required=True, help="PDF files or folders of PDFs")

    run = commands.add_parser("run", help="score the ways of searching on a gold file")
    run.add_argument("gold")
    run.add_argument("--docs", nargs="+", required=True, help="PDF files or folders of PDFs")
    run.add_argument("--embedding-model", action="append", metavar="NAME",
                     help="a fastembed model (repeat to compare); default %s" % utils.DEFAULT_EMBEDDING_MODEL)
    run.add_argument("--reranker", metavar="NAME", help="a fastembed cross-encoder, which adds hybrid+rerank")
    run.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH, help="results the reranker sorts (%(default)s)")
    run.add_argument("--judge", action="append", choices=STRATEGIES, metavar="SEARCH",
                     help="also answer and check the answers for this search (repeat); the first embedding model is used")
    run.add_argument("--judge-limit", type=int, help="only the first N questions")
    run.add_argument("--judge-pause", type=float, default=0.0, help="seconds between questions, for rate limits")
    run.add_argument("--resamples", type=int, default=RESAMPLES)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--markdown", help="also write the report here")
    run.add_argument("--json", help="also write every number (and the judged answers) here")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return {"extract": command_extract, "check": command_check, "run": command_run}[args.command](args)
    except (GoldError, FileNotFoundError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

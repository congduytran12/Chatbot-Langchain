"""tools/rag_eval.py: reading the gold set and the PDFs, the ways of searching, the scores and intervals, the judge and the
command line. No model, key or network: a hashing embedder and fake chat models stand in, and the PDFs are made here."""
import json
import textwrap
import zlib

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pypdf import PdfWriter

import assistant
import providers
import utils
from tools import rag_eval


# ---- stand-ins ------------------------------------------------------------------------------------------------

def make_pdf(pages):
    """A small valid PDF with a page for each text of `pages` (ASCII text, wrapped to lines of 80 characters)."""

    def escape(line):
        return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
               3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"}
    kids = []
    for number, text in enumerate(pages):
        page, content = 4 + 2 * number, 5 + 2 * number
        kids.append("%d 0 R" % page)
        lines = textwrap.wrap(text, 80) or [""]
        data = ("BT /F1 10 Tf 12 TL 40 760 Td\n" + "\n".join("(%s) '" % escape(line) for line in lines)
                + "\nET").encode("latin-1")
        objects[page] = ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                         "/Resources << /Font << /F1 3 0 R >> >> >>" % content).encode()
        objects[content] = b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"
    objects[2] = ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(kids), len(pages))).encode()
    out, offsets = b"%PDF-1.4\n", {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += b"%d 0 obj\n" % number + objects[number] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offsets[number] for number in sorted(objects))
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


class BagEmbeddings(Embeddings):
    """Word-overlap embeddings: the vector counts the words of a text in buckets given by a hash of the word."""

    def __init__(self, size=256):
        self.size = size

    def vector(self, text):
        vector = [0.0] * self.size
        for token in rag_eval.tokens(text):
            vector[zlib.crc32(token.encode()) % self.size] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.vector(text) for text in texts]

    def embed_query(self, text):
        return self.vector(text)


class FakeClock:
    """Time that moves only when a test moves it: stands in for the time module of rag_eval."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def filler(start, count):
    return " ".join("Note %d: the staff room is cleaned every evening and the rota is on the notice board." % n
                    for n in range(start, start + count))


CAFE = ["The Harbor Cafe opens at 7:45 am on weekdays and serves coffee, tea and rolls.",
        "Deliveries of milk and bread arrive on Tuesday mornings. The terrace of the cafe seats twelve guests."]
FERRY = ["Adult ferry tickets cost eleven euros; children travel for half the price.",
         "The ferry to Marstrand leaves from pier four every hour, from nine in the morning."]

GOLD = [
    {"id": "q1", "question": "When does the Harbor Cafe open on weekdays?", "answer": "At 7:45 am.", "file": "cafe.pdf",
     "evidence": ["opens at 7:45 am"], "language": "en"},
    {"id": "q2", "question": "On what day do deliveries of bread arrive?", "answer": "On Tuesday mornings.",
     "file": "cafe.pdf", "evidence": ["deliveries of milk and bread arrive on tuesday"], "language": "en"},
    {"id": "q3", "question": "How many guests does the terrace seat?", "answer": "Twelve.", "file": "cafe.pdf",
     "page": 2, "evidence": ["terrace of the cafe seats twelve guests"], "language": "en"},
    {"id": "q4", "question": "How much is an adult ferry ticket?", "answer": "Eleven euros.", "file": "ferry.pdf",
     "evidence": ["ferry tickets cost eleven euros"], "language": "sv"},
    {"id": "q5", "question": "Where does the ferry to Marstrand leave from?", "answer": "Pier four.", "file": "ferry.pdf",
     "evidence": ["ferry to marstrand leaves from pier four", "marstrand leaves from pier four every hour"],
     "language": "sv"},
]


def write_gold(path, rows):
    path.write_text("\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def pdfs(tmp_path):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "cafe.pdf").write_bytes(make_pdf(CAFE))
    (folder / "ferry.pdf").write_bytes(make_pdf(FERRY))
    return str(folder)


@pytest.fixture
def gold_file(tmp_path):
    return write_gold(tmp_path / "gold.jsonl", GOLD)


@pytest.fixture
def gold_of(tmp_path):
    """gold_of(rows): the questions of a gold file made of these rows."""
    made = []

    def build(rows):
        made.append(None)
        return rag_eval.load_gold(write_gold(tmp_path / ("gold%d.jsonl" % len(made)), rows))

    return build


@pytest.fixture
def corpus(pdfs):
    return rag_eval.load_corpus([pdfs])


@pytest.fixture
def long_corpus(tmp_path):
    """One file of one long page, so that it is cut into several chunks."""
    folder = tmp_path / "long"
    folder.mkdir()
    (folder / "long.pdf").write_bytes(make_pdf(["The vault code is kept in the red folder. " + filler(0, 60)]))
    return rag_eval.load_corpus([str(folder)])


# ---- text ------------------------------------------------------------------------------------------------------

def test_normalise_joins_ligatures_accents_hyphens_and_spacing():
    assert rag_eval.normalise("Of\u00adfice  \ufb01le\n\tPlan") == "office file plan"
    assert rag_eval.normalise("Cà phê") == rag_eval.normalise("Ca\u0300 phe\u0302") == "cà phê"
    assert rag_eval.normalise("zero\u200bwidth") == "zerowidth"


def test_tokens_are_the_words_including_vietnamese_syllables():
    assert rag_eval.tokens("Giờ mở cửa: 7h45!") == ["giờ", "mở", "cửa", "7h45"]


def test_bm25_prefers_the_document_with_the_rare_word():
    docs = [rag_eval.tokens(t) for t in ["the cafe opens early", "the ferry leaves hourly from pier four",
                                         "the cafe closes late"]]
    scores = rag_eval.BM25(docs).scores(rag_eval.tokens("when does the ferry leave pier"))
    assert int(np.argmax(scores)) == 1
    assert scores[0] == scores[2] > 0  # both only share "the"


def test_bm25_ignores_unknown_words_and_empty_corpora():
    assert not rag_eval.BM25([["a", "b"]]).scores(["zzz"]).any()
    assert rag_eval.BM25([]).scores(["a"]).shape == (0,)
    assert not rag_eval.BM25([[], []]).scores(["a"]).any()


def test_rrf_puts_what_both_searches_found_first_and_keeps_the_order_of_ties():
    assert rag_eval.rrf([[1, 2, 3], [3, 4, 1]]) == [1, 3, 2, 4]
    assert rag_eval.rrf([[5], []]) == [5]


# ---- the gold set ----------------------------------------------------------------------------------------------

def test_load_gold_reads_the_questions(gold_file):
    gold = rag_eval.load_gold(gold_file)
    assert [q["id"] for q in gold] == ["q1", "q2", "q3", "q4", "q5"]
    assert gold[4]["_norm"] == ["ferry to marstrand leaves from pier four", "marstrand leaves from pier four every hour"]
    assert gold[2]["page"] == 2


def test_load_gold_lists_every_problem_with_its_line(tmp_path):
    path = write_gold(tmp_path / "bad.jsonl", [
        GOLD[0],
        "{oops",
        {"id": "q3", "answer": "x", "file": "cafe.pdf", "evidence": []},
        {**GOLD[0]},
        {**GOLD[1], "page": 0},
        "[1, 2]",
        {**GOLD[1], "id": "q9", "evidence": ["fine", "   "]},
    ])
    with pytest.raises(rag_eval.GoldError) as error:
        rag_eval.load_gold(path)
    message = str(error.value)
    assert "line 2: not valid JSON" in message
    assert 'line 3: "question" must be a non-empty string' in message
    assert 'line 3: "evidence" must be a list of one or more non-empty phrases' in message
    assert "line 4: the id q1 is used twice" in message
    assert 'line 5: "page" must be a whole number from 1' in message
    assert "line 6: each line must be a JSON object" in message
    assert 'line 7: "evidence"' in message
    assert "line 1:" not in message


def test_an_empty_gold_file_is_refused(tmp_path):
    with pytest.raises(rag_eval.GoldError, match="no questions"):
        rag_eval.load_gold(write_gold(tmp_path / "empty.jsonl", []))


# ---- the PDFs --------------------------------------------------------------------------------------------------

def test_the_corpus_is_the_chunks_the_app_makes(corpus):
    assert corpus.summary() == {"cafe.pdf": {"pages": 2, "chunks": 2}, "ferry.pdf": {"pages": 2, "chunks": 2}}
    assert [rag_eval.page_of(c) for c in corpus.chunks] == [1, 2, 1, 2]
    assert [rag_eval.source_name(c) for c in corpus.chunks][:2] == ["cafe.pdf", "cafe.pdf"]
    assert [c.page_content for c in corpus.chunks] == [c.page_content for c in assistant.split_documents(corpus.docs)]


def test_pdfs_are_found_in_folders_and_as_files(tmp_path, pdfs):
    assert [p.rsplit("/", 1)[1] for p in rag_eval.find_pdfs([pdfs])] == ["cafe.pdf", "ferry.pdf"]
    assert len(rag_eval.find_pdfs([pdfs + "/cafe.pdf"])) == 1
    with pytest.raises(FileNotFoundError):
        rag_eval.find_pdfs([str(tmp_path / "nothing")])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No PDF found"):
        rag_eval.find_pdfs([str(empty)])
    other = tmp_path / "other"
    other.mkdir()
    (other / "cafe.pdf").write_bytes(make_pdf(["x"]))
    with pytest.raises(ValueError, match="Two PDFs are named cafe.pdf"):
        rag_eval.find_pdfs([pdfs, str(other)])


def test_a_pdf_without_text_is_refused(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(tmp_path / "scan.pdf", "wb") as handle:
        writer.write(handle)
    with pytest.raises(ValueError, match="no text"):
        rag_eval.load_corpus([str(tmp_path)])


@pytest.fixture
def unreadable(tmp_path):
    """A readable PDF next to three that pypdf cannot read: one cut short, an empty file, one with a password."""
    folder = tmp_path / "unreadable"
    folder.mkdir()
    (folder / "a-cafe.pdf").write_bytes(make_pdf(CAFE))
    (folder / "cut.pdf").write_bytes(make_pdf(FERRY)[:300])
    (folder / "empty.pdf").write_bytes(b"")
    protected = PdfWriter()
    protected.add_blank_page(width=100, height=100)
    protected.encrypt("secret")
    with open(folder / "protected.pdf", "wb") as handle:
        protected.write(handle)
    return folder


@pytest.mark.parametrize("name, said", [("cut.pdf", "cut.pdf could not be read as a PDF ("),
                                        ("empty.pdf", "empty.pdf could not be read as a PDF (EmptyFileError"),
                                        ("protected.pdf", "protected.pdf is protected by a password")])
def test_a_pdf_that_cannot_be_read_is_named_in_the_error(unreadable, name, said):
    with pytest.raises(ValueError) as error:
        rag_eval.load_corpus([str(unreadable / name)])
    assert said in str(error.value)
    assert isinstance(error.value.__cause__, Exception)  # the reader's own error is kept for whoever wants it


def test_the_commands_report_an_unreadable_pdf_and_do_not_end_in_a_traceback(unreadable, gold_file, bag, capsys):
    for name in ("cut.pdf", "empty.pdf", "protected.pdf"):
        for command in (["extract", str(unreadable / name)],
                        ["check", gold_file, "--docs", str(unreadable / "a-cafe.pdf"), str(unreadable / name)],
                        ["run", gold_file, "--docs", str(unreadable / name)]):
            assert rag_eval.main(command) == 2, command
            error = capsys.readouterr().err
            assert name in error and "Traceback" not in error, (command, error)
            assert "a-cafe.pdf" not in error  # the readable file is not blamed


def test_check_accepts_evidence_that_is_inside_a_chunk(corpus, gold_of):
    assert rag_eval.check_gold(gold_of(GOLD), corpus) == ([], [])


def test_check_names_the_problem_of_each_kind_of_bad_evidence(corpus, gold_of):
    def problems_of(**changes):
        return rag_eval.check_gold(gold_of([{**GOLD[0], **changes}]), corpus)[0]

    assert "the file menu.pdf is not among the PDFs read (cafe.pdf, ferry.pdf)" in problems_of(file="menu.pdf")[0]
    assert "cafe.pdf has no page 7" in problems_of(page=7)[0]
    assert '"opens at ten" is not in cafe.pdf (compared' in problems_of(evidence=["opens at ten"])[0]
    assert "is not in cafe.pdf page 2" in problems_of(page=2)[0]  # the phrase is on page 1
    assert len(problems_of(evidence=["opens at ten", "also missing", "opens at 7:45 am"])) == 2  # each phrase on its own


def test_check_finds_a_phrase_that_runs_over_a_chunk_border(long_corpus, gold_of):
    page = rag_eval.normalise(long_corpus.docs[0].page_content)
    first = long_corpus.normalised[0]
    assert len(long_corpus.chunks) >= 3 and page.startswith(first)
    across = page[len(first) - 380:len(first) + 20]  # starts before the second chunk does, ends after the first one
    row = {"id": "x", "question": "q?", "answer": "a", "file": "long.pdf", "evidence": [across]}
    problems, _ = rag_eval.check_gold(gold_of([row]), long_corpus)
    assert "runs over the border of a chunk" in problems[0]


def test_check_warns_about_phrases_that_would_match_too_much(long_corpus, gold_of):
    rows = [{"id": "short", "question": "q?", "answer": "a", "file": "long.pdf", "evidence": ["red folder"]},
            {"id": "common", "question": "q?", "answer": "a", "file": "long.pdf", "evidence": ["the staff room is cleaned"]}]
    problems, warnings = rag_eval.check_gold(gold_of(rows), long_corpus)
    assert problems == []
    assert any(w.startswith("short:") and "very short" in w for w in warnings)
    assert any(w.startswith("common:") and "chunks of long.pdf" in w for w in warnings)


def test_relevance_needs_the_file_the_page_and_a_phrase(corpus, gold_of):
    q1, q2, q3 = gold_of(GOLD[:3])
    cafe1, cafe2, ferry1, _ = corpus.chunks
    assert rag_eval.is_relevant(q1, cafe1) and not rag_eval.is_relevant(q1, cafe2)
    assert rag_eval.is_relevant(q2, cafe2) and not rag_eval.is_relevant(q2, ferry1)
    assert rag_eval.is_relevant(q3, cafe2)
    same_text_elsewhere = Document(page_content=cafe2.page_content, metadata={"source": "/x/menu.pdf", "page": 1})
    assert not rag_eval.is_relevant(q3, same_text_elsewhere)  # another file
    assert not rag_eval.is_relevant(q3, Document(page_content=cafe2.page_content, metadata=cafe2.metadata | {"page": 0}))
    assert rag_eval.first_relevant_rank(q2, [cafe1, ferry1, cafe2]) == 3
    assert rag_eval.first_relevant_rank(q2, [cafe1, ferry1]) is None


# ---- the ways of searching -------------------------------------------------------------------------------------

def test_cached_embeddings_embed_each_text_once_and_keep_queries_apart():
    class Counting(Embeddings):
        def __init__(self):
            self.documents, self.queries = [], []

        def embed_documents(self, texts):
            self.documents += texts
            return [[float(len(t)), 1.0] for t in texts]

        def embed_query(self, text):
            self.queries.append(text)
            return [float(len(text)), 2.0]

    inner = Counting()
    cached = rag_eval.CachedEmbeddings(inner)
    assert cached.embed_documents(["a", "b", "a"]) == [[1.0, 1.0]] * 3
    cached.embed_documents(["b", "c"])
    assert inner.documents == ["a", "b", "c"]
    assert cached.embed_query("a") == [1.0, 2.0]  # not the vector of the passage "a"
    cached.embed_query("a")
    assert inner.queries == ["a"]


def test_the_retriever_embeds_every_chunk_once(corpus):
    class Counting(BagEmbeddings):
        calls = 0

        def embed_documents(self, texts):
            Counting.calls += len(texts)
            return super().embed_documents(texts)

    rag_eval.Retriever(corpus, Counting())
    assert Counting.calls == len(corpus.chunks)  # the app's store and the evaluation share the vectors


def test_dense_search_orders_chunks_as_the_stores_similarity_search_does(long_corpus):
    # random vectors: no two chunks are equally similar, so the order is not a matter of how ties are broken
    retriever = rag_eval.Retriever(long_corpus, DeterministicFakeEmbedding(size=32))
    for query in ("Where is the vault code kept?", "Note 7 cleaned evening", "red folder"):
        by_store = [d.page_content for d in retriever.store.similarity_search(query, k=len(long_corpus.chunks))]
        assert [retriever.chunks[i].page_content for i in retriever.dense_order(query)] == by_store


def test_mmr_is_the_search_the_app_makes(long_corpus):
    retriever = rag_eval.Retriever(long_corpus, BagEmbeddings())
    for query in ("Where is the vault code kept?", "who cleans the staff room", "notice board rota"):
        mine = [assistant.document_passage(d) for d in retriever.rank("mmr", query)[:assistant.KNOWLEDGE_PASSAGES]]
        assert mine == assistant.search_knowledge(retriever.store, query)


def test_every_search_finds_the_chunk_that_shares_the_question_words(corpus, gold_of):
    retriever = rag_eval.Retriever(corpus, BagEmbeddings(), reranker=lambda query, texts: [-len(t) for t in texts])
    gold = gold_of(GOLD[:4])
    for strategy in rag_eval.STRATEGIES:
        for question in gold:
            found = retriever.rank(strategy, question["question"])
            assert rag_eval.first_relevant_rank(question, found) is not None, (strategy, question["id"])
    assert rag_eval.first_relevant_rank(gold[3], retriever.rank("bm25", gold[3]["question"])) == 1


def test_bm25_gives_nothing_for_words_it_does_not_know_and_dense_does_not_fail(corpus):
    retriever = rag_eval.Retriever(corpus, BagEmbeddings())
    assert retriever.rank("bm25", "xyzzy plugh") == []
    assert len(retriever.rank("dense", "???")) == len(corpus.chunks)  # no words, no similarity, still an order


def test_the_reranker_sorts_the_fused_results(corpus):
    seen = {}

    def reranker(query, texts):
        seen["texts"] = texts
        return [1.0 if "marstrand" in t else 0.0 for t in texts]

    retriever = rag_eval.Retriever(corpus, BagEmbeddings(), reranker, rerank_depth=3)
    found = retriever.rank("hybrid+rerank", "cafe tea rolls ferry pier", depth=2)
    assert len(seen["texts"]) == 3 and len(found) == 2
    fused = retriever.rank("hybrid", "cafe tea rolls ferry pier", depth=3)
    assert [c.page_content for c in found] == sorted(
        [c.page_content for c in fused], key=lambda t: "marstrand" not in t)[:2]


def test_the_reranker_made_from_a_fastembed_cross_encoder_gives_a_plain_score_for_each_text(corpus, monkeypatch):
    import sys, types

    class Encoder:
        def __init__(self, model_name):
            self.model_name = model_name

        @staticmethod
        def list_supported_models():
            return [{"model": "fake/reranker"}]

        def rerank(self, query, documents):  # as fastembed's: one float for each document, in the order given
            return (np.float32(len(text)) for text in documents)

    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", types.SimpleNamespace(TextCrossEncoder=Encoder))
    rerank = rag_eval.make_reranker("fake/reranker")
    assert rerank("question", ["a", "abc", "ab"]) == [1.0, 3.0, 2.0]
    retriever = rag_eval.Retriever(corpus, BagEmbeddings(), rerank, rerank_depth=3)
    assert len(retriever.rank("hybrid+rerank", "cafe tea rolls ferry pier", depth=2)) == 2
    with pytest.raises(ValueError, match="does not list the reranker"):
        rag_eval.make_reranker("no/such-model")


def test_unusable_searches_are_refused(corpus):
    retriever = rag_eval.Retriever(corpus, BagEmbeddings())
    with pytest.raises(ValueError, match="needs a reranker"):
        retriever.rank("hybrid+rerank", "ferry")
    with pytest.raises(ValueError, match="Unknown strategy"):
        retriever.rank("magic", "ferry")


# ---- scores ----------------------------------------------------------------------------------------------------

def test_metrics_come_from_the_rank_of_the_first_right_chunk():
    arrays = rag_eval.metric_arrays([1, 3, None, 5, 10])
    assert arrays["hit@1"].tolist() == [1, 0, 0, 0, 0]
    assert arrays["hit@4"].tolist() == [1, 1, 0, 0, 0]
    assert arrays["hit@10"].tolist() == [1, 1, 0, 1, 1]
    assert arrays["mrr"].tolist() == pytest.approx([1, 1 / 3, 0, 0.2, 0.1])


def test_intervals_surround_the_mean_are_repeatable_and_shrink_with_more_questions():
    values = np.array([1.0] * 30 + [0.0] * 20)
    low, high = rag_eval.interval(values, rag_eval.bootstrap_indices(50, 1000, seed=1))
    assert 0.4 < low < 0.6 < high < 0.8
    assert (low, high) == rag_eval.interval(values, rag_eval.bootstrap_indices(50, 1000, seed=1))
    more = np.array([1.0] * 300 + [0.0] * 200)
    low2, high2 = rag_eval.interval(more, rag_eval.bootstrap_indices(500, 1000, seed=1))
    assert high2 - low2 < (high - low) / 2


def test_the_comparison_with_a_search_is_paired():
    base = {"hit@4": np.array([1.0, 0.0, 1.0, 0.0] * 10)}
    same = rag_eval.compare(base, base, rag_eval.bootstrap_indices(40, 200, seed=0))
    assert same["hit@4"] == {"diff": 0.0, "ci": (0.0, 0.0)}
    better = {"hit@4": np.array([1.0, 1.0, 1.0, 0.0] * 10)}  # 10 more questions found, none lost
    result = rag_eval.compare(better, base, rag_eval.bootstrap_indices(40, 2000, seed=0))["hit@4"]
    assert result["diff"] == pytest.approx(0.25)
    assert result["ci"][0] > 0.1  # paired, so the 10 questions that changed are seen against none that got worse


def test_run_evaluation_scores_every_search_with_every_model(corpus, gold_of):
    gold = gold_of(GOLD)
    models = {"bag-256": BagEmbeddings(256), "bag-64": BagEmbeddings(64)}
    reranker = lambda query, texts: [-len(t) for t in texts]  # noqa: E731
    report, ranked = rag_eval.run_evaluation(gold, corpus, models, reranker, resamples=200)
    assert list(report["models"]) == ["bag-256", "bag-64"]
    assert report["strategies"] == ["dense", "mmr", "bm25", "hybrid", "hybrid+rerank"]
    assert report["questions"] == 5 and report["chunks"] == 4 and report["baseline"] == "mmr"
    assert report["files"]["cafe.pdf"] == {"pages": 2, "chunks": 2}
    entry = report["models"]["bag-256"]["bm25"]
    assert set(entry["ranks"]) == {"q1", "q2", "q3", "q4", "q5"} and entry["scores"]["hit@4"]["mean"] == 1.0
    assert {lang: v["questions"] for lang, v in entry["by_language"].items()} == {"en": 3, "sv": 2}
    assert entry["by_language"]["en"]["hit@4"] == entry["by_language"]["sv"]["hit@4"] == 1.0
    assert report["models"]["bag-256"]["mmr"]["vs_baseline"]["hit@4"] == {"diff": 0.0, "ci": (0.0, 0.0)}
    assert set(ranked) == {"bag-256", "bag-64"} and len(ranked["bag-256"]["mmr"]) == 5
    assert report["timing"]["bag-256"]["chunks_seconds"] > 0 and report["timing"]["bag-256"]["query_ms"] >= 0
    assert all(report["models"]["bag-256"][name]["search_ms"] >= 0 for name in report["strategies"])
    json.dumps(report)  # plain data


def test_the_time_of_embedding_is_the_models_own_and_not_that_of_loading_it_or_of_building_the_stores(
        corpus, gold_of, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rag_eval, "time", clock)

    class Slow(BagEmbeddings):
        def load(self):
            clock.now += 50.0  # downloading and loading the model

        def embed_documents(self, texts):
            clock.now += 3.0
            return super().embed_documents(texts)

    build = assistant.build_knowledge

    def slow_stores(docs, embeddings):
        store = build(docs, embeddings)
        clock.now += 100.0  # what the stores and the indexes cost, apart from the embedding
        return store

    monkeypatch.setattr(assistant, "build_knowledge", slow_stores)
    report, _ = rag_eval.run_evaluation(gold_of(GOLD[:2]), corpus, {"slow": Slow()}, resamples=20)
    assert report["timing"]["slow"]["chunks_seconds"] == pytest.approx(3.0)


def test_each_model_is_released_before_the_next_one_is_loaded(corpus, gold_of, monkeypatch):
    import gc, weakref

    live, most_at_once, retrievers, found_alive = set(), [0], [], []

    class Watched(rag_eval.Retriever):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            retrievers.append(weakref.ref(self))

    class Tracked(BagEmbeddings):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def load(self):
            gc.collect()
            found_alive.append(sum(ref() is not None for ref in retrievers))  # what the models before this one left
            live.add(self.name)
            most_at_once[0] = max(most_at_once[0], len(live))

        def release(self):
            live.discard(self.name)

    monkeypatch.setattr(rag_eval, "Retriever", Watched)
    embedders = {name: Tracked(name) for name in ("a", "b", "c")}
    report, _ = rag_eval.run_evaluation(gold_of(GOLD[:2]), corpus, embedders, resamples=20)
    assert list(report["models"]) == ["a", "b", "c"]
    assert most_at_once[0] == 1 and live == set()  # never two models at once, and none kept at the end
    assert found_alive == [0, 0, 0]  # the search structures of a model are dropped too
    json.dumps(report)  # what is kept is data


def test_without_a_reranker_that_search_is_left_out(corpus, gold_of):
    gold = gold_of(GOLD[:2])
    report, _ = rag_eval.run_evaluation(gold, corpus, {"bag": BagEmbeddings()}, resamples=50)
    assert "hybrid+rerank" not in report["strategies"] and report["rerank_depth"] is None


def test_the_markdown_report_has_a_table_for_each_model_and_the_misses_of_the_app(corpus, gold_of):
    report = rag_eval.run_evaluation(gold_of(GOLD), corpus, {"bag": BagEmbeddings()}, resamples=100)[0]
    report["models"]["bag"]["mmr"]["ranks"] = {"q1": 1, "q2": 7, "q3": None, "q4": 4, "q5": 5}
    text = rag_eval.render_markdown(report)
    assert "# Retrieval quality" in text and "5 questions about 2 PDFs (4 chunks of up to 1000 characters" in text
    assert "## bag" in text and "| Search | hit@1 | hit@4 | hit@10 | MRR@10 | hit@4 vs mmr | ms |" in text
    assert "Embedding the 4 chunks took " in text and " ms, on the machine that ran this" in text
    assert "| mmr |" in text and "(the app)" in text
    for strategy in ("dense", "bm25", "hybrid"):
        assert "| %s |" % strategy in text
    assert "Only 5 questions" in text  # too few for narrow intervals
    assert "An interval such as [100–100] only says that every question was found" in text
    assert "q2 (rank 7), q3 (not in the first 10), q5 (rank 5)" in text
    assert "`hit@4` by the language of the question" in text and "en (n=3)" in text and "sv (n=2)" in text


def test_the_report_has_no_language_table_when_no_question_names_a_language(corpus, gold_of):
    gold = gold_of([{k: v for k, v in row.items() if k != "language"} for row in GOLD[:3]])
    report, _ = rag_eval.run_evaluation(gold, corpus, {"bag": BagEmbeddings()}, resamples=50)
    assert "by the language" not in rag_eval.render_markdown(report)


# ---- answers and faithfulness ----------------------------------------------------------------------------------

VERDICT = '{"claims": [{"claim": "opens 7:45", "supported": true}, {"claim": "serves tea", "supported": false}], ' \
          '"matches_reference": true}'


def test_the_judges_reply_is_read_from_inside_other_text():
    reply = "Here you go:\n```json\n%s\n```" % VERDICT
    assert rag_eval.parse_judgement(reply) == {"claims": 2, "supported": 1, "matches_reference": True}
    assert rag_eval.parse_judgement('{"claims": [], "matches_reference": false}') == {
        "claims": 0, "supported": 0, "matches_reference": False}


@pytest.mark.parametrize("reply", [
    "", "no json here", "{broken", "[1, 2]", '{"claims": "x", "matches_reference": true}',
    '{"claims": [{"claim": "a", "supported": "yes"}], "matches_reference": true}',
    '{"claims": [1], "matches_reference": true}', '{"claims": []}'])
def test_a_reply_that_cannot_be_trusted_is_not_read(reply):
    assert rag_eval.parse_judgement(reply) is None


class Recorder(FakeListChatModel):
    seen: list = []

    def _call(self, messages, *args, **kwargs):
        self.seen.append("\n".join(str(m.content) for m in messages))
        return super()._call(messages, *args, **kwargs)


def test_each_question_is_answered_with_the_apps_prompt_and_then_judged(corpus, gold_of):
    gold = gold_of(GOLD[:2])
    retriever = rag_eval.Retriever(corpus, BagEmbeddings())
    ranked = [retriever.rank("mmr", q["question"]) for q in gold]
    llm = Recorder(responses=["<think>hmm</think>It opens at 7:45 am [1].", VERDICT, "I do not know.",
                              '{"claims": [], "matches_reference": false}'], seen=[])
    rows = rag_eval.answer_and_judge(gold, ranked, llm)
    assert [r["id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["answer"] == "It opens at 7:45 am [1]."  # the reasoning is stripped as in the app
    assert rows[0]["judgement"] == {"claims": 2, "supported": 1, "matches_reference": True}
    assert rows[0]["passages"][0].startswith("cafe.pdf, page")
    assert rows[1]["judgement"]["claims"] == 0
    answer_prompt, judge_prompt = llm.seen[0], llm.seen[1]
    assert "numbered sources below may help" in answer_prompt and "[1] cafe.pdf, page 1" in answer_prompt
    assert "Reference answer: At 7:45 am." in judge_prompt and "It opens at 7:45 am [1]." in judge_prompt
    assert len(llm.seen) == 4


def test_a_failing_provider_costs_one_question_not_the_run(corpus, gold_of):
    gold = gold_of(GOLD[:3])
    ranked = [corpus.chunks[:2]] * 3
    replies = iter([providers.ProviderError("No provider answered"), "An answer.", VERDICT, "Another answer.", "no json"])

    class Flaky:
        def invoke(self, messages):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return type("Reply", (), {"content": reply})()

    rows = rag_eval.answer_and_judge(gold, ranked, Flaky(), limit=3)
    assert rows[0]["error"] == "No provider answered" and "judgement" not in rows[0]
    assert rows[1]["judgement"]["supported"] == 1
    assert rows[2]["answer"] == "Another answer." and rows[2]["judgement"] is None
    assert len(rag_eval.answer_and_judge(gold, ranked, FakeListChatModel(responses=["a", VERDICT]), limit=1)) == 1


def test_judgements_are_averaged_per_answer():
    rows = [{"judgement": {"claims": 4, "supported": 4, "matches_reference": True}},
            {"judgement": {"claims": 2, "supported": 1, "matches_reference": False}},
            {"judgement": {"claims": 0, "supported": 0, "matches_reference": False}},  # an answer that says it does not know
            {"judgement": None},
            {"error": "down"}]
    summary = rag_eval.summarise_judgements(rows, resamples=200)
    assert (summary["questions"], summary["judged"], summary["without_claims"], summary["unreadable_or_failed"]) == (5, 3, 1, 2)
    assert summary["faithfulness"]["mean"] == pytest.approx(0.75)  # (4/4 + 1/2) / 2: answers without claims are not counted
    assert summary["matches_reference"]["mean"] == pytest.approx(1 / 3)
    assert rag_eval.summarise_judgements([{"error": "x"}])["faithfulness"] is None


# ---- command line ----------------------------------------------------------------------------------------------

@pytest.fixture
def bag(monkeypatch):
    monkeypatch.setattr(rag_eval, "make_embeddings", lambda name: BagEmbeddings())


def test_extract_prints_the_chunks_of_a_page(pdfs, capsys):
    assert rag_eval.main(["extract", pdfs + "/cafe.pdf", "--page", "2"]) == 0
    out = capsys.readouterr().out
    assert "page 2" in out and "opens at 7:45" not in out
    assert "terrace of the cafe seats twelve guests" in " ".join(out.split())  # the PDF's line breaks are kept as they are
    assert rag_eval.main(["extract", pdfs + "/cafe.pdf", "--page", "9"]) == 1


def test_check_says_ok_or_lists_the_problems(pdfs, gold_file, tmp_path, capsys):
    assert rag_eval.main(["check", gold_file, "--docs", pdfs]) == 0
    assert capsys.readouterr().out.startswith("OK: 5 questions, 2 files, 4 chunks")
    bad = write_gold(tmp_path / "bad.jsonl", [{**GOLD[0], "evidence": ["opens at ten"]}])
    assert rag_eval.main(["check", bad, "--docs", pdfs]) == 1
    out = capsys.readouterr().out
    assert 'problem: q1: "opens at ten" is not in cafe.pdf' in out and "1 problem:" in out


def test_a_broken_gold_file_or_folder_is_reported_not_raised(pdfs, tmp_path, capsys):
    assert rag_eval.main(["check", write_gold(tmp_path / "g.jsonl", ["{oops"]), "--docs", pdfs]) == 2
    assert "line 1: not valid JSON" in capsys.readouterr().err
    assert rag_eval.main(["check", str(tmp_path / "missing.jsonl"), "--docs", pdfs]) == 2


def test_run_writes_the_report_and_every_number(pdfs, gold_file, tmp_path, bag, capsys):
    markdown, data = tmp_path / "report.md", tmp_path / "results.json"
    code = rag_eval.main(["run", gold_file, "--docs", pdfs, "--resamples", "100", "--markdown", str(markdown),
                          "--json", str(data), "--embedding-model", "bag-a", "--embedding-model", "bag-b"])
    assert code == 0
    out = capsys.readouterr().out
    assert "## bag-a" in out and "## bag-b" in out
    assert markdown.read_text(encoding="utf-8").strip() == out.strip()
    report = json.loads(data.read_text(encoding="utf-8"))
    assert report["questions"] == 5 and set(report["models"]) == {"bag-a", "bag-b"}


def test_run_makes_the_folder_of_its_reports(pdfs, gold_file, tmp_path, bag):
    # evaluation/results/ is in .gitignore, so the documented command meets a folder that does not exist
    markdown, data = tmp_path / "results" / "deeper" / "report.md", tmp_path / "results" / "results.json"
    code = rag_eval.main(["run", gold_file, "--docs", pdfs, "--resamples", "50", "--markdown", str(markdown),
                          "--json", str(data)])
    assert code == 0
    assert markdown.read_text(encoding="utf-8").startswith("# Retrieval quality")
    assert json.loads(data.read_text(encoding="utf-8"))["questions"] == 5
    assert [p.name for p in markdown.parent.iterdir()] == ["report.md"]  # no temporary file is left


def test_a_report_path_that_cannot_be_a_file_is_refused_before_the_run(pdfs, gold_file, tmp_path, bag, capsys,
                                                                       monkeypatch):
    ran = []
    monkeypatch.setattr(rag_eval, "run_evaluation", lambda *args, **kwargs: ran.append(1))
    folder, file = tmp_path / "a-folder", tmp_path / "a-file"
    folder.mkdir()
    file.write_text("x", encoding="utf-8")
    for path, said in ((folder, "is a folder; give a file name"), (file / "report.md", "Cannot write")):
        assert rag_eval.main(["run", gold_file, "--docs", pdfs, "--json", str(path)]) == 2
        assert said in capsys.readouterr().err
    assert ran == []  # an hour of work is not spent on a report that could not be saved


def test_a_report_is_written_whole_or_not_at_all(tmp_path):
    path = tmp_path / "report.md"
    rag_eval.write_report(str(path), "old report")
    assert path.read_text(encoding="utf-8") == "old report\n"

    class Stopped:  # the run is stopped while the new report is being written
        def __add__(self, other):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        rag_eval.write_report(str(path), Stopped())
    assert path.read_text(encoding="utf-8") == "old report\n"  # the report that was there is still whole
    assert [p.name for p in tmp_path.iterdir()] == ["report.md"]


def test_a_report_that_is_being_written_is_not_seen_and_two_runs_do_not_mix_their_reports(tmp_path):
    import threading

    path = str(tmp_path / "report.md")
    rag_eval.write_report(path, "old report")
    opened, go = threading.Event(), threading.Event()

    class NotReadyYet:  # text that waits for the test, at the moment when the writer already has its file open
        def __add__(self, other):
            opened.set()
            assert go.wait(10)
            return "first, short" + other

    first = threading.Thread(target=rag_eval.write_report, args=(path, NotReadyYet()))
    first.start()
    assert opened.wait(10)
    with open(path, encoding="utf-8") as handle:
        assert handle.read() == "old report\n"  # a reader meets the report that was there, not an empty file
    rag_eval.write_report(path, "second report, which is longer " * 100)  # another run finishes in the meantime
    go.set()
    first.join(10)
    with open(path, encoding="utf-8") as handle:
        assert handle.read() == "first, short\n"  # the one that finished last is there, whole: no part of the other
    assert [p.name for p in tmp_path.iterdir()] == ["report.md"]


def test_run_refuses_a_gold_set_whose_evidence_is_not_in_the_chunks(pdfs, tmp_path, bag, capsys):
    bad = write_gold(tmp_path / "bad.jsonl", [{**GOLD[0], "evidence": ["opens at ten"]}])
    assert rag_eval.main(["run", bad, "--docs", pdfs]) == 1
    assert "would count as misses" in capsys.readouterr().err


def test_run_can_answer_and_judge_for_chosen_searches(pdfs, gold_file, tmp_path, bag, monkeypatch, capsys):
    llm = Recorder(responses=["An answer [1].", VERDICT], seen=[])
    monkeypatch.setattr(rag_eval, "make_llm", lambda: llm)
    data = tmp_path / "results.json"
    code = rag_eval.main(["run", gold_file, "--docs", pdfs, "--resamples", "50", "--judge", "mmr", "--judge", "bm25",
                          "--judge-limit", "2", "--json", str(data)])
    assert code == 0
    out = capsys.readouterr().out
    assert "## Answers checked against their passages" in out and "| mmr | 2 |" in out and "| bm25 | 2 |" in out
    judge = json.loads(data.read_text(encoding="utf-8"))["judge"]
    assert judge["embedding_model"] == utils.DEFAULT_EMBEDDING_MODEL
    assert [row["id"] for row in judge["answers"]["mmr"]] == ["q1", "q2"]
    assert len(llm.seen) == 8  # two questions, two searches, an answer and a verdict each


def test_judging_needs_a_provider_and_a_reranker_for_that_search(pdfs, gold_file, bag, monkeypatch, capsys):
    monkeypatch.setattr(utils, "setting", lambda name: None)
    assert rag_eval.main(["run", gold_file, "--docs", pdfs, "--judge", "mmr"]) == 2
    assert "needs a hosted provider" in capsys.readouterr().err
    assert rag_eval.main(["run", gold_file, "--docs", pdfs, "--judge", "hybrid+rerank"]) == 2
    assert "needs --reranker" in capsys.readouterr().err


def test_an_unusable_embedding_model_or_reranker_is_named():
    pytest.importorskip("fastembed")
    with pytest.raises(ValueError, match="cannot be used: fastembed does not list it"):
        rag_eval.make_embeddings("no/such-model")
    with pytest.raises(ValueError, match="does not list the reranker"):
        rag_eval.make_reranker("no/such-model")
    assert rag_eval.make_embeddings(utils.DEFAULT_EMBEDDING_MODEL).model_name == utils.DEFAULT_EMBEDDING_MODEL

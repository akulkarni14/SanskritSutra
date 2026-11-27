import copy
import hashlib
import io
import json
import math
from datetime import date
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from app.config import DATA
from app.corpus import Corpus
from app.documents import extract_pdf, MAX_BYTES
from app.evaluation import metrics, run
from app.generation import answer, validate_citations
from app.learn import Learn, daily_id
from app.main import create_app
from app.nlp import normalize, tokens, devanagari
from app.retrieval import Retriever, DenseIndex, reciprocal_rank_fusion, RetrievalUnavailable
from app.schemas import Passage, SearchRequest, EvaluationRequest


@pytest.fixture(scope="module")
def corpus():
    return Corpus()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def test_corpus_provenance(corpus):
    assert len(corpus.passages) == corpus.manifest["record_count"]
    assert corpus.by_id["dcs-50186"].sanskrit_text == "yogaś cittavṛttinirodhaḥ"
    assert corpus.by_id["dcs-50186"].verse_ref == "YS, 1.2.1"
    assert corpus.sources["dcs"]["licence_id"] == "CC-BY-4.0"


@pytest.mark.parametrize("field", ["passage_id", "verse_ref", "sanskrit_text", "provenance"])
def test_missing_schema_fields(corpus, field):
    record = corpus.passages[0].model_dump()
    del record[field]
    with pytest.raises(ValidationError):
        Passage.model_validate(record)


def write_corpus(tmp_path, records, sources):
    (tmp_path / "manifests").mkdir()
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    (tmp_path / "corpus.jsonl").write_bytes(content)
    (tmp_path / "manifests/corpus.json").write_text(json.dumps({"sha256": hashlib.sha256(content).hexdigest(), "record_count": len(records), "version": "test"}))
    (tmp_path / "manifests/sources.json").write_text(json.dumps(sources))


def test_duplicate_detection(corpus, tmp_path):
    record = corpus.passages[0].model_dump(mode="json")
    write_corpus(tmp_path, [record, record], corpus.sources)
    with pytest.raises(ValueError, match="Duplicate"):
        Corpus(tmp_path)


@pytest.mark.parametrize("change", ["source", "licence", "translation", "source_ref"])
def test_source_integrity(corpus, tmp_path, change):
    record = corpus.passages[0].model_dump(mode="json")
    if change == "source": record["source_id"] = "unknown"
    if change == "licence": record["licence_id"] = "invented"
    if change == "source_ref": record["provenance"]["source_record_id"] = "missing"
    if change == "translation": record["translations"] = [{"translation_id": "x", "text": "example", "translator": "", "source_url": "https://example.org", "licence_id": "unknown"}]
    write_corpus(tmp_path, [record], corpus.sources)
    with pytest.raises(ValueError): Corpus(tmp_path)


def test_source_missing_licence_url(corpus, tmp_path):
    sources = copy.deepcopy(corpus.sources)
    del sources["dcs"]["licence_url"]
    write_corpus(tmp_path, [corpus.passages[0].model_dump(mode="json")], sources)
    with pytest.raises(ValueError, match="licence_url"): Corpus(tmp_path)


def test_normalization():
    assert normalize("  a\u0304tman\n") == "ātman"
    assert normalize("योग") == "yoga"
    assert devanagari("yogaś cittavṛttinirodhaḥ") == "योगश् चित्तवृत्तिनिरोधः"
    assert tokens("śāntiḥ। ŚĀNTIḤ") == ["śāntiḥ", "śāntiḥ"]


def test_lexical_and_no_mutation(corpus):
    before = corpus.passages[1].model_dump_json()
    engine = Retriever(corpus)
    response = engine.search(SearchRequest(query="cittavṛttinirodhaḥ"))
    assert response.results[0].passage.passage_id == "dcs-50186"
    assert corpus.passages[1].model_dump_json() == before
    assert not engine.search(SearchRequest(query="zxqnonexistenttoken")).results


def test_devanagari_search(corpus):
    assert Retriever(corpus).search(SearchRequest(query="योगश्चित्तवृत्तिनिरोधः")).results[0].passage.passage_id == "dcs-50186"


def test_rrf():
    ids, scores, ranks = reciprocal_rank_fusion({"a": ["one", "two"], "b": ["two", "three"]}, 60)
    assert ids[0] == "two"
    assert scores["two"] == pytest.approx(1/62 + 1/61)
    assert ranks["two"] == {"a": 2, "b": 1}


def test_hybrid_components(corpus):
    class FixtureDense:
        def search(self, query): return [("dcs-50186", .9), ("dcs-50185", .7)]
    result = Retriever(corpus, FixtureDense()).search(SearchRequest(query="cittavṛttinirodhaḥ", method="hybrid"))
    assert result.results[0].passage.passage_id == "dcs-50186"
    assert result.results[0].component_ranks == {"bm25": 1, "dense": 1}


def test_faiss_local_fixture(corpus, tmp_path):
    import faiss
    dense = DenseIndex(corpus, tmp_path)
    # Deterministic fixture verifies vector index mechanics, not language quality.
    vectors = np.zeros((len(corpus.passages), 3), dtype="float32")
    vectors[:, 1] = 1
    vectors[1] = [1, 0, 0]
    dense.index = faiss.IndexFlatIP(3)
    dense.index.add(vectors)
    class FixtureEncoder:
        def encode(self, text, **kwargs): return np.array([[1, 0, 0]], dtype="float32")
    dense.model = FixtureEncoder()
    assert dense.search("test")[0] == ("dcs-50186", 1.0)


def test_dense_missing_index(corpus, tmp_path):
    with pytest.raises(RetrievalUnavailable): DenseIndex(corpus, tmp_path).load()


def test_metrics_multiple():
    result = metrics(["x", "a", "b"], {"a": 1, "b": 2})
    assert result["recall@5"] == 1
    assert result["mrr@10"] == .5
    assert result["ndcg@10"] == pytest.approx((1/math.log2(3) + 3/math.log2(4)) / (3 + 1/math.log2(3)))


def test_metrics_edges():
    assert metrics([], {"a": 1}) == {"recall@5": 0, "recall@10": 0, "mrr@10": 0, "ndcg@10": 0}
    assert metrics(["a"], {}) is None
    assert metrics(["a", "a"], {"a": 1, "b": 1})["recall@5"] == .5
    assert metrics(["a"], {"a": 1})["ndcg@10"] == 1
    assert metrics([str(i) for i in range(10)] + ["a"], {"a": 1})["mrr@10"] == 0


def test_evaluation_artifact(corpus, tmp_path):
    result = run(Retriever(corpus), EvaluationRequest(), tmp_path)
    assert result["human_reviewed_questions"] == 0
    assert len(result["excluded"]) == 2
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert result["corpus_sha256"] == corpus.sha256


def test_citations(corpus):
    assert validate_citations(["dcs-50186"], ["dcs-50186"], corpus)
    assert not validate_citations(["made-up"], ["dcs-50186"], corpus)
    assert not validate_citations(["dcs-50185"], ["dcs-50186"], corpus)


def test_generation_disabled(corpus, monkeypatch):
    monkeypatch.delenv("SUTRA_GENERATION_ENABLED", raising=False)
    assert answer(Retriever(corpus), SearchRequest(query="citta")).status == "disabled"


def test_unsupported_abstention(corpus):
    class NeverCall:
        def generate(self, *args): pytest.fail("Unsupported query should not invoke provider")
    assert answer(Retriever(corpus), SearchRequest(query="quantum supercomputer"), NeverCall()).status == "abstained"


def test_generated_citations(corpus):
    class Provider:
        def generate(self, *args): return {"interpretation": "Tentative interpretation", "citations": ["dcs-50186"], "abstain": False}
    result = answer(Retriever(corpus), SearchRequest(query="yogaś cittavṛttinirodhaḥ"), Provider())
    assert result.status == "generated"
    assert result.trace_id
    class BadProvider:
        def generate(self, *args): return {"interpretation": "Bad", "citations": ["fiction"], "abstain": False}
    assert answer(Retriever(corpus), SearchRequest(query="yogaś cittavṛttinirodhaḥ"), BadProvider()).status == "abstained"


def test_learning(corpus):
    learn = Learn(corpus)
    assert "correct_option_id" not in learn.public("source-ys-1-2")
    assert daily_id(learn.daily, date(2026, 1, 1)) == daily_id(learn.daily, date(2026, 1, 1))
    assert daily_id([], date.today()) is None


def test_api_search_and_errors(client):
    assert client.get("/api/health").status_code == 200
    response = client.post("/api/research/search", json={"query": "citta", "limit": 3})
    assert response.status_code == 200
    assert len(response.json()["results"]) == 3
    assert client.post("/api/research/search", json={"query": " "}).status_code == 422
    assert client.post("/api/research/search", json={"query": "citta", "limit": 999}).status_code == 422
    assert client.post("/api/research/search", json={"query": "citta", "text_ids": ["fake"]}).status_code == 422
    assert client.get("/api/corpus/passages/fake").status_code == 404
    assert client.get("/api/corpus/sources/dcs").json()["licence_id"] == "CC-BY-4.0"
    assert client.get("/api/research/related/dcs-50186").status_code == 200


def test_api_progress_and_challenge(client):
    route = "/api/learn/challenges/source-ys-1-2/attempt"
    assert client.post(route, json={"option_id": "ys-1-2"}).json()["correct"]
    assert not client.post(route, json={"option_id": "ys-1-1"}).json()["correct"]
    assert client.get("/api/learn/progress").json()["challenges"][0]["correct"] == 1
    assert client.post(route, json={"option_id": "invalid"}).status_code == 422
    assert client.post("/api/learn/progress/dcs-50185").status_code == 200
    assert len(client.get("/api/learn/progress").json()["read"]) == 1
    assert client.delete("/api/learn/progress").json()["reset"]
    assert not client.get("/api/learn/progress").json()["read"]


def test_document_lifecycle(client):
    response = client.post("/api/documents/extract", data={"text": "yogaś cittavṛttinirodhaḥ"})
    assert response.status_code == 200
    did = response.json()["document_id"]
    assert client.get("/api/documents").json()[0]["document_id"] == did
    assert client.get(f"/api/documents/{did}").json()["pages"][0]["text"] == "yogaś cittavṛttinirodhaḥ"
    result = client.post("/api/documents/analyze", json={"document_id": did, "text": "cittavṛttinirodhaḥ"})
    assert result.json()["results"][0]["passage"]["passage_id"] == "dcs-50186"
    assert client.delete(f"/api/documents/{did}").json()["deleted"]
    assert not client.get("/api/documents").json()
    assert client.get(f"/api/documents/{did}").status_code == 404
    assert client.post("/api/documents/analyze", json={"document_id": did, "text": "citta"}).status_code == 404
    assert client.delete("/api/documents/nonexistent").status_code == 404
    assert client.post("/api/documents/extract", data={"text": " "}).status_code == 422


def pdf_fixture(text="A text-based PDF fixture"):
    from reportlab.pdfgen import canvas
    output = io.BytesIO()
    pdf = canvas.Canvas(output)
    if text: pdf.drawString(30, 700, text)
    pdf.showPage()
    pdf.save()
    return output.getvalue()


def test_pdf_extraction():
    pages = extract_pdf(pdf_fixture(), "test.pdf", "application/pdf")
    assert pages[0].page == 1
    assert "PDF fixture" in pages[0].text


@pytest.mark.parametrize("raw,name,mime", [(b"evil", "file.pdf", "application/pdf"), (b"%PDF-x", "file.exe", "application/pdf"), (b"%PDF-x", "file.pdf", "text/plain"), (b"x" * (MAX_BYTES + 1), "file.pdf", "application/pdf")])
def test_file_rejection(raw, name, mime):
    with pytest.raises(ValueError): extract_pdf(raw, name, mime)


def test_blank_pdf():
    with pytest.raises(ValueError, match="No selectable text"):
        extract_pdf(pdf_fixture(""), "blank.pdf", "application/pdf")


def test_api_pdf(client):
    response = client.post("/api/documents/extract", files={"file": ("../safe.pdf", pdf_fixture(), "application/pdf")})
    assert response.status_code == 200
    assert response.json()["pages"][0]["page"] == 1
    assert client.post("/api/documents/extract", files={"file": ("bad.pdf", b"bad", "application/pdf")}).status_code == 422


def test_cross_origin_mutation_denied(client):
    assert client.post("/api/learn/progress/dcs-50185", headers={"Origin": "https://evil.example"}).status_code == 403

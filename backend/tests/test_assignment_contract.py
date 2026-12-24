import math
import json
import pytest
from fastapi.testclient import TestClient
from app.evaluation import metrics
from app.main import create_app
from app.artifacts import export_json
from app.config import ROOT


def test_api_preserves_assignment_routes():
    with TestClient(create_app()) as client:
        paths = set(client.get("/openapi.json").json()["paths"])
        assert {
            "/api/health", "/api/option2/summary", "/api/option2/search",
            "/api/option2/answer", "/api/option2/study",
            "/api/option2/study/search", "/api/option2/semantic",
        } <= paths
        assert client.get("/api/health").json()["status"] == "ok"


def test_request_boundaries():
    with TestClient(create_app()) as client:
        for query in ("", " ", "\x00"):
            assert client.post("/api/option2/search", json={"query": query}).status_code == 422
        assert client.post("/api/option2/search", json={"query": "king", "limit": 31}).status_code == 422
        assert client.post("/api/option2/search", json={"query": "king"},
                           headers={"Origin": "https://example.org"}).status_code == 403
        assert client.post("/api/option2/search", content="x" * 65537).status_code == 413


def test_metrics_multiple():
    result = metrics(["x", "a", "b"], {"a": 1, "b": 2})
    assert result["recall@5"] == 1
    assert result["mrr@10"] == .5
    assert result["ndcg@10"] == pytest.approx(
        (1/math.log2(3) + 3/math.log2(4)) / (3 + 1/math.log2(3)))


def test_metrics_edges():
    assert metrics([], {"a": 1}) == {"recall@5": 0, "recall@10": 0, "mrr@10": 0, "ndcg@10": 0}
    assert metrics(["a"], {}) is None
    assert metrics(["a", "a"], {"a": 1, "b": 1})["recall@5"] == .5
    assert metrics(["a"], {"a": 1})["ndcg@10"] == 1
    assert metrics([str(i) for i in range(10)] + ["a"], {"a": 1})["mrr@10"] == 0


def test_portable_exports_preserve_measured_values(tmp_path):
    source, target = tmp_path / "source.json", tmp_path / "export.json"
    original = {"config": {"data": str(ROOT / "data/option2")},
                "metrics": {"recall@10": 0.125}, "query": "an unchanged query"}
    source.write_text(json.dumps(original), encoding="utf-8")
    export_json(source, target)
    result = json.loads(target.read_text(encoding="utf-8"))
    assert result["config"]["data"] == "data/option2"
    assert result["metrics"] == original["metrics"]
    assert result["query"] == original["query"]
    assert json.loads(source.read_text(encoding="utf-8")) == original

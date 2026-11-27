import json
import numpy as np
import pytest
from app.embedding_assignment import clean, prepare, load_rows, evaluate_vectors


def test_unicode():
    assert clean("  a\u0304\n b  ") == "ā b"


def test_alignment_leakage_and_determinism(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for split, sa, en in [("test", "shared\ntest", "same\ntest-en"),
                           ("dev", "shared\ndev", "other\ndev-en"),
                           ("train", "unique\ntrain", "same\ntrain-en")]:
        (raw / f"{split}.sn").write_text(sa, encoding="utf-8")
        (raw / f"{split}.en").write_text(en, encoding="utf-8")
    one, two = tmp_path / "one", tmp_path / "two"
    assert prepare(raw, one, (10, 10, 10)) == prepare(raw, two, (10, 10, 10))
    assert len(load_rows(one / "train.jsonl")) == 1
    assert len(load_rows(one / "dev.jsonl")) == 1
    with pytest.raises(ValueError, match="exists"):
        prepare(raw, one)


def test_bad_alignment(tmp_path):
    (tmp_path / "test.sn").write_text("a\nb")
    (tmp_path / "test.en").write_text("a")
    with pytest.raises(ValueError, match="Unaligned"):
        prepare(tmp_path, tmp_path / "output")


def test_real_faiss_metrics():
    rows = [{"id": "a", "english": "first"}, {"id": "b", "english": "second"}]
    result = evaluate_vectors(np.eye(2, dtype="float32"), np.eye(2, dtype="float32"), rows)
    assert all(v == 1 for v in result["metrics"].values())
    reverse = evaluate_vectors(np.eye(2, dtype="float32")[::-1].copy(), np.eye(2, dtype="float32"), rows)
    assert reverse["metrics"]["mrr@10"] == .5


def test_downloaded_splits_are_disjoint():
    from app.config import ROOT
    directory = ROOT / "data/option2"
    if not directory.exists():
        pytest.skip("Optional downloaded assignment data absent")
    seen_sa, seen_en = set(), set()
    for split in ("train", "dev", "test"):
        for row in load_rows(directory / f"{split}.jsonl"):
            assert row["sanskrit"] not in seen_sa
            assert row["english"].casefold() not in seen_en
            seen_sa.add(row["sanskrit"]); seen_en.add(row["english"].casefold())


def test_assignment_summary_api():
    from fastapi.testclient import TestClient
    from app.main import create_app
    with TestClient(create_app()) as client:
        response = client.get("/api/option2/summary")
        assert response.status_code == 200
        assert response.json()["status"] in {"trained", "not_trained"}
        assert client.post("/api/option2/search", json={"query": ""}).status_code == 422

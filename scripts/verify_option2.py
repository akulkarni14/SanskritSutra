"""Integration check: reload the checkpoint and reproduce saved test rankings."""
import json
import os
os.environ["CROSSLINGUAL_ASSIGNMENT_RUN"] = "storage/option2-run"
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from fastapi.testclient import TestClient
from app.config import ROOT
from app.embedding_assignment import evaluate_vectors
from app.main import create_app

if __name__ == "__main__":
    torch.set_num_threads(4)
    directory = ROOT / "storage/option2-run"
    rows = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(str(directory / "model"), device="cpu", local_files_only=True)
    documents = model.encode([r["sanskrit"] for r in rows], normalize_embeddings=True)
    assert np.allclose(documents, np.load(directory / "documents.npy"), atol=2e-5)
    queries = model.encode([r["english"] for r in rows], normalize_embeddings=True)
    actual = evaluate_vectors(queries, documents, rows)
    saved = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    assert actual["metrics"] == saved["results"]["trained_dense"]["metrics"]
    with TestClient(create_app()) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/option2/summary").json()["status"] == "trained"
        response = client.post("/api/option2/search", json={"query": rows[0]["english"], "limit": 5})
        assert response.status_code == 200, response.text
        assert [r["id"] for r in response.json()["results"]] == actual["queries"][0]["retrieved"][:5]
        sample = response.json()
    notebook = json.loads((ROOT / "notebooks/option2_encoder_colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(c.get("execution_count") is None for c in notebook["cells"] if c["cell_type"] == "code")
    output = ROOT / "research/option2"
    output.mkdir(parents=True, exist_ok=True)
    (output / "sample-output.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Checkpoint vectors and full test metrics reproduced; API health, summary and trained search passed; notebook JSON validated (not Colab-executed).")

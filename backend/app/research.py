"""Local, source-preserving research corpus and retrieval service.

The canonical DCS records live in ``data/sanskrit`` and are never modified by
this module.  Search-only representations and lazy in-memory embeddings are
derived from those records at run time.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import ASSIGNMENT_RUN, DATA
from .errors import RetrievalUnavailable
from .nlp import normalize, tokens


class ResearchCorpus:
    def __init__(self, directory: Path = DATA / "sanskrit"):
        self.directory = directory
        raw = (directory / "corpus.jsonl").read_bytes()
        # Git may check JSONL out with CRLF on Windows. The manifest hashes the
        # canonical LF representation so validation remains cross-platform.
        canonical_raw = raw.replace(b"\r\n", b"\n")
        manifest = json.loads((directory / "manifests" / "corpus.json").read_text(encoding="utf-8"))
        if hashlib.sha256(canonical_raw).hexdigest() != manifest["sha256"]:
            raise ValueError("Sanskrit corpus does not match its versioned manifest")
        self.manifest = manifest
        self.sources = json.loads((directory / "manifests" / "sources.json").read_text(encoding="utf-8"))
        self.passages = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        self.by_id = {passage["passage_id"]: passage for passage in self.passages}
        if len(self.passages) != manifest["record_count"] or len(self.by_id) != len(self.passages):
            raise ValueError("Sanskrit corpus has a record-count or identifier error")
        for passage in self.passages:
            source = self.sources.get(passage.get("source_id"))
            if not source or passage.get("licence_id") != source.get("licence_id"):
                raise ValueError("A Sanskrit corpus record has invalid provenance")

    @property
    def version(self) -> str:
        return self.manifest["version"]

    def searchable(self, passage: dict) -> str:
        return " ".join([
            passage["sanskrit_text"], passage.get("transliteration") or "",
            passage["verse_ref"], passage["text_title"], *passage.get("lemmas", []),
        ])

    def public(self, passage: dict) -> dict:
        source = self.sources[passage["source_id"]]
        return {
            "passage_id": passage["passage_id"], "text_id": passage["text_id"],
            "text_title": passage["text_title"], "verse_ref": passage["verse_ref"],
            "sanskrit_text": passage["sanskrit_text"], "transliteration": passage.get("transliteration"),
            "devanagari": passage.get("devanagari"), "source_id": passage["source_id"],
            "source_url": passage["provenance"]["source_url"], "licence_id": passage["licence_id"],
            "licence_url": source["licence_url"], "attribution": source["attribution"],
            "processing": passage["provenance"].get("processing", []),
            "translations": passage.get("translations", []),
        }


def _rrf(rankings: dict[str, list[str]], k: int = 60) -> tuple[list[str], dict[str, float], dict[str, dict[str, int]]]:
    scores: dict[str, float] = {}
    components: dict[str, dict[str, int]] = {}
    for method, identifiers in rankings.items():
        for rank, identifier in enumerate(dict.fromkeys(identifiers), 1):
            scores[identifier] = scores.get(identifier, 0) + 1 / (k + rank)
            components.setdefault(identifier, {})[method] = rank
    return sorted(scores, key=lambda identifier: (-scores[identifier], identifier)), scores, components


class ResearchService:
    """BM25, local dense retrieval, and transparent reciprocal-rank fusion."""
    def __init__(self, corpus: ResearchCorpus | None = None):
        self.corpus = corpus or ResearchCorpus()
        self.bm25 = BM25Okapi([tokens(self.corpus.searchable(p)) for p in self.corpus.passages])
        self._model = None
        self._embeddings = None
        self._lock = threading.RLock()

    def _dense(self, query: str) -> list[tuple[str, float]]:
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(str(ASSIGNMENT_RUN / "model"), device="cpu", local_files_only=True)
                    self._embeddings = np.asarray(self._model.encode(
                        [normalize(self.corpus.searchable(p)) for p in self.corpus.passages],
                        normalize_embeddings=True,
                    ), dtype="float32")
                except Exception as exc:
                    raise RetrievalUnavailable(
                        "Local dense retrieval is unavailable. BM25 search remains available."
                    ) from exc
            vector = np.asarray(self._model.encode([normalize(query)], normalize_embeddings=True), dtype="float32")[0]
            scores = self._embeddings @ vector
        return sorted(
            [(passage["passage_id"], float(score)) for passage, score in zip(self.corpus.passages, scores)],
            key=lambda item: (-item[1], item[0]),
        )

    def search(self, query: str, method: str = "hybrid", limit: int = 8) -> dict:
        lexical: list[tuple[str, float]] = []
        dense: list[tuple[str, float]] = []
        if method in {"bm25", "hybrid"}:
            scores = self.bm25.get_scores(tokens(query))
            lexical = sorted(
                [(passage["passage_id"], float(score)) for passage, score in zip(self.corpus.passages, scores) if score > 0],
                key=lambda item: (-item[1], item[0]),
            )
        if method in {"dense", "hybrid"}:
            dense = self._dense(query)
        component_ranks: dict[str, dict[str, int]] = {}
        if method == "hybrid":
            identifiers, scores, component_ranks = _rrf({"bm25": [p for p, _ in lexical[:60]], "dense": [p for p, _ in dense[:60]]})
            ranked = [(identifier, scores[identifier]) for identifier in identifiers]
        elif method == "bm25":
            ranked = lexical
        else:
            ranked = dense
        results = []
        for rank, (identifier, score) in enumerate(ranked[:limit], 1):
            results.append({**self.corpus.public(self.corpus.by_id[identifier]), "rank": rank,
                            "score": score, "method": method,
                            "component_ranks": component_ranks.get(identifier, {})})
        warning = ("No matching source passage was found in the indexed corpus."
                   if not results else
                   "Results are ranked evidence, not a scholarly answer or calibrated probability.")
        return {"query": query, "normalized_query": normalize(query), "method": method,
                "corpus_version": self.corpus.version, "results": results, "warning": warning}

    def related(self, passage_id: str) -> dict:
        passage = self.corpus.by_id.get(passage_id)
        if not passage:
            raise KeyError(passage_id)
        result = self.search(passage["sanskrit_text"], method="bm25", limit=5)
        result["results"] = [item for item in result["results"] if item["passage_id"] != passage_id]
        return result

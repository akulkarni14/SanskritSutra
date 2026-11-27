import hashlib
import json
import threading
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from .config import MODEL, REVISION, STORAGE
from .nlp import tokens, normalize, VERSION as NLP_VERSION
from .schemas import SearchRequest, Hit, SearchResponse


class RetrievalUnavailable(Exception):
    pass


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60):
    scores, components = {}, {}
    for method, ids in rankings.items():
        for rank, pid in enumerate(dict.fromkeys(ids), 1):
            scores[pid] = scores.get(pid, 0.0) + 1 / (k + rank)
            components.setdefault(pid, {})[method] = rank
    return sorted(scores, key=lambda pid: (-scores[pid], pid)), scores, components


class DenseIndex:
    def __init__(self, corpus, directory: Path = STORAGE / "index"):
        self.corpus, self.directory = corpus, directory
        self.model = self.index = None
        self.lock = threading.RLock()

    def signature(self):
        return {"corpus_sha256": self.corpus.sha256, "model": MODEL, "revision": REVISION,
                "normalization": NLP_VERSION, "similarity": "cosine / normalized IndexFlatIP"}

    def encoder(self, download=False):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(MODEL, revision=REVISION, device="cpu",
                    cache_folder=str(STORAGE / "models"), local_files_only=not download, trust_remote_code=False)
            except Exception as exc:
                raise RetrievalUnavailable("Embedding model unavailable. Run scripts/build_index.py --download; BM25 remains available.") from exc
        return self.model

    def build(self, download=False):
        import faiss
        with self.lock:
            encoder = self.encoder(download)
            embeddings = np.asarray(encoder.encode([normalize(self.corpus.searchable(p)) for p in self.corpus.passages],
                normalize_embeddings=True, show_progress_bar=True), dtype="float32")
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
            self.directory.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.directory / "passages.faiss"))
            metadata = {**self.signature(), "passage_ids": [p.passage_id for p in self.corpus.passages],
                        "dimension": embeddings.shape[1], "index_sha256": hashlib.sha256((self.directory / "passages.faiss").read_bytes()).hexdigest(),
                        "resolved_revision": getattr(encoder[0].auto_model.config, "_commit_hash", None) or (REVISION if len(REVISION) == 40 else None)}
            (self.directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            self.index = index
            return metadata

    def load(self):
        try:
            import faiss
            metadata = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
            if any(metadata.get(k) != v for k, v in self.signature().items()):
                raise ValueError("Stale index")
            if metadata["passage_ids"] != [p.passage_id for p in self.corpus.passages]:
                raise ValueError("Index passage order mismatch")
            if hashlib.sha256((self.directory / "passages.faiss").read_bytes()).hexdigest() != metadata["index_sha256"]:
                raise ValueError("Index hash mismatch")
            self.index = faiss.read_index(str(self.directory / "passages.faiss"))
        except Exception as exc:
            raise RetrievalUnavailable("Dense index missing or stale. Build the index first; BM25 remains available.") from exc

    def search(self, query):
        with self.lock:
            if self.index is None:
                self.load()
            vector = np.asarray(self.encoder().encode([normalize(query)], normalize_embeddings=True), dtype="float32")
            scores, indices = self.index.search(vector, len(self.corpus.passages))
        return [(self.corpus.passages[int(i)].passage_id, float(score)) for i, score in zip(indices[0], scores[0]) if i >= 0]


class Retriever:
    def __init__(self, corpus, dense=None):
        self.corpus = corpus
        # Whole-passage alias supports joined Devanagari, not general sandhi splitting.
        self.tokenized = [tokens(corpus.searchable(p)) + ["".join(tokens(p.sanskrit_text))] for p in corpus.passages]
        self.dense = dense or DenseIndex(corpus)

    def search(self, request: SearchRequest) -> SearchResponse:
        eligible = {p.passage_id for p in self.corpus.passages if not request.text_ids or p.text_id in request.text_ids}
        lexical = []
        dense = []
        if request.method in ("bm25", "hybrid"):
            if self.tokenized:
                scores = BM25Okapi(self.tokenized, k1=request.bm25_k1, b=request.bm25_b).get_scores(tokens(request.query))
                lexical = sorted([(p.passage_id, float(s)) for p, s in zip(self.corpus.passages, scores)
                                  if p.passage_id in eligible and s > 0], key=lambda pair: (-pair[1], pair[0]))
        if request.method in ("dense", "hybrid"):
            dense = [(pid, score) for pid, score in self.dense.search(request.query) if pid in eligible]
        components = {}
        if request.method == "hybrid":
            # Identical bounded candidate pools; filtering happens before fusion.
            ids, scores, components = reciprocal_rank_fusion({"bm25": [p for p, _ in lexical[:50]], "dense": [p for p, _ in dense[:50]]}, request.rrf_k)
            ranked = [(pid, scores[pid]) for pid in ids]
        else:
            ranked = lexical if request.method == "bm25" else dense
        hits = [Hit(passage=self.corpus.by_id[pid], rank=i, score=score, method=request.method,
                    component_ranks=components.get(pid, {})) for i, (pid, score) in enumerate(ranked[:request.limit], 1)]
        warning = ("No matching lexical evidence was found. The indexed corpus does not provide enough verified evidence to answer reliably."
                   if not hits else "Retrieved candidates are not verified answers. Scores are ranking signals, not probabilities. This corpus has no English translations; English semantic retrieval is experimental.")
        return SearchResponse(query=request.query, method=request.method, results=hits, warning=warning, corpus_version=self.corpus.version)

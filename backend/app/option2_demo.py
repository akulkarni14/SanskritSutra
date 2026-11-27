import json
import threading
import os
from pathlib import Path
import numpy as np
from .embedding_assignment import clean
from .generation import configured_provider, GroundedOutput, INSUFFICIENT
from .nlp import tokens
from .multilingual import normalize_query, token_windows, passage_ranking, fingerprint, VERSION
from .errors import RetrievalUnavailable
from .config import setting


class AssignmentDemo:
    def __init__(self, directory: Path):
        self.directory = directory
        self.model = self.index = None
        self.lock = threading.Lock()
        self.chunk_vectors = None
        self.translation_index = None

    def answer(self, query, provider=None, input_script='auto', passage_mode='original'):
        evidence = (self.search(query) if input_script == 'auto' and passage_mode == 'original'
                    else self.search(query, input_script=input_script, passage_mode=passage_mode))
        base = {"evidence": evidence, "interpretation": None, "citations": [], "provided_passage_ids": []}
        if provider is None and setting("GENERATION_ENABLED", "false").lower() != "true":
            return {**base, "status": "disabled", "warning": "Generation is disabled. Retrieved passages remain available."}
        # Conservative gate is explicitly a lexical heuristic, not confidence.
        stop = {"the", "a", "an", "and", "of", "to", "in", "is", "what", "does", "this", "say", "about", "how", "was", "with", "by", "for", "on", "his", "their", "who"}
        query_tokens = set(tokens(evidence.get('normalized_query', query))) - stop
        passages = [r for r in evidence["results"] if len(query_tokens & set(tokens(r["english"] + " " + r["sanskrit"]))) >= 2][:3]
        if not passages:
            return {**base, "status": "abstained", "warning": INSUFFICIENT}
        payload = [{"passage_id": r["id"], "sanskrit": r["sanskrit"], "translation": r["english"],
                    "translator": "M. N. Dutt (Itihasa attribution)", "source_url": r["source_url"]} for r in passages]
        allowed = {p["passage_id"] for p in payload}
        base["provided_passage_ids"] = [p["passage_id"] for p in payload]
        try:
            result = GroundedOutput.model_validate((provider or configured_provider()).generate(query, payload))
            if result.abstain or not result.citations or not set(result.citations).issubset(allowed) or not result.interpretation.strip():
                return {**base, "status": "abstained", "warning": INSUFFICIENT}
            return {**base, "status": "generated", "interpretation": result.interpretation,
                    "citations": list(dict.fromkeys(result.citations)),
                    "warning": "AI interpretation, not a verified translation. Citation IDs were checked; semantic faithfulness was not."}
        except Exception:
            return {**base, "status": "unavailable", "warning": "The generation provider is unavailable or returned invalid output. Retrieved evidence remains available."}

    def search(self, query, limit=5, input_script='auto', passage_mode='original'):
        normalized = normalize_query(query, input_script)
        if passage_mode == 'bilingual':
            if input_script != 'auto' or any('\u0900' <= c <= '\u097f' for c in query):
                raise ValueError('Translation-assisted mode expects English input')
            from .semantic_search import TranslationIndex, fuse
            # Load existing model and source windows, preserving their source checks.
            source = self.search(query, limit=100, passage_mode='chunked')
            with self.lock:
                selection_path = self.directory/'semantic-selection.json'
                if not selection_path.exists():
                    raise RetrievalUnavailable('Semantic configuration missing; run semantic_benchmark.py evaluate.')
                selection = json.loads(selection_path.read_text(encoding='utf-8'))
                if self.translation_index is None:
                    self.translation_index = TranslationIndex(self.directory, self.model, self.rows)
                dense, lexical = self.translation_index.rankings(normalized)
                rankings = [[r['id'] for r in source['results']], dense, lexical]
                ids = fuse(rankings, selection['weights'], k=selection['rrf_k'], limit=limit)
                by_id = {r['id']:r for r in self.rows}
                results = []
                for pid in ids:
                    ranks = {name: ranking.index(pid)+1 for name,ranking in zip(('sanskrit_dense','translation_dense','translation_bm25'),rankings) if pid in ranking}
                    score = sum(w/(selection['rrf_k']+ranking.index(pid)+1) for w,ranking in zip(selection['weights'],rankings) if pid in ranking)
                    row = by_id[pid]
                    results.append({**row, 'score':score, 'component_ranks':ranks,
                        'source_url':f"https://github.com/rahular/itihasa/blob/37df077a80c83dbba1598afbdb079674b9bf6daa/data/{row['source_split']}.sn#L{row['source_line']}", 'licence':'Apache-2.0'})
                return {'query':query,'normalized_query':normalized,
                    'processing':{'input_script':input_script,'passage_mode':passage_mode,'query_windows':source['processing']['query_windows']},
                    'warning':'Translation-assisted search uses attributed English translations to locate linked Sanskrit. This is not Sanskrit-only retrieval or a calibrated confidence score. Relevance remains experimental; line IDs are not verse references.',
                    'results':results}
        if passage_mode not in ('original', 'chunked'):
            raise ValueError('Unknown passage mode')
        with self.lock:
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.rows = json.loads((self.directory / "documents.json").read_text(encoding="utf-8"))
                vectors = np.load(self.directory / "documents.npy", allow_pickle=False)
                self.vectors = vectors.astype("float32")
                try:
                    import faiss
                    self.index = faiss.IndexFlatIP(vectors.shape[1])
                    self.index.add(self.vectors)
                except (ImportError, OSError):
                    # Windows application control can block FAISS's native DLL.
                    # Vectors are already L2-normalized, so a NumPy dot product
                    # is the identical cosine ranking fallback for this small local index.
                    self.index = None
                self.model = SentenceTransformer(str(self.directory / "model"), device="cpu", local_files_only=True)
            query_windows = 1
            if passage_mode == 'chunked':
                if self.chunk_vectors is None:
                    path = self.directory / 'chunk-manifest.json'
                    if not path.exists():
                        raise RetrievalUnavailable('Token-window index is missing. Run scripts/evaluate_multilingual.py.')
                    manifest = json.loads(path.read_text(encoding='utf-8'))
                    if manifest['version'] != VERSION or manifest['fingerprint'] != fingerprint(self.directory):
                        raise RetrievalUnavailable('Token-window index is stale; rebuild it for this checkpoint.')
                    self.chunks = json.loads((self.directory/'chunks.json').read_text(encoding='utf-8'))
                    self.chunk_vectors = np.load(self.directory/'chunk-vectors.npy',allow_pickle=False)
                    if len(self.chunks) != len(self.chunk_vectors):
                        self.chunk_vectors = None
                        raise RetrievalUnavailable('Token-window index is inconsistent.')
                windows = token_windows(normalized, self.model.tokenizer)
                query_windows = len(windows)
                encoded = self.model.encode([w['text'] for w in windows], normalize_embeddings=True)
                hits = passage_ranking(encoded, self.chunk_vectors, self.chunks, limit)
                by_id = {r['id']:r for r in self.rows}
                selected = [{**by_id[h['passage_id']], 'score':h['score'],
                             'matched_excerpt':h['chunk']} for h in hits]
            else:
                vector = self.model.encode([normalized], normalize_embeddings=True)
                if self.index is not None:
                    scores, indices = self.index.search(np.asarray(vector, dtype='float32'), min(limit,len(self.rows)))
                    selected = [{**self.rows[i], 'score':float(s)} for s,i in zip(scores[0],indices[0]) if i>=0]
                else:
                    scores = self.vectors @ np.asarray(vector, dtype='float32')[0]
                    indices = np.argsort(-scores, kind='stable')[:limit]
                    selected = [{**self.rows[int(i)], 'score':float(scores[int(i)])} for i in indices]
            return {'query':query, 'normalized_query':normalized,
                    'processing':{'input_script':input_script,'passage_mode':passage_mode,'query_windows':query_windows},
                    'warning':'Experimental retrieval, not verified answers. Window scores may match only part of a passage. English text is attributed to M. N. Dutt; dataset line IDs are not verse references.',
                    'results':[{**r, 'source_url':f"https://github.com/rahular/itihasa/blob/37df077a80c83dbba1598afbdb079674b9bf6daa/data/{r['source_split']}.sn#L{r['source_line']}",
                                'licence':'Apache-2.0'} for r in selected]}

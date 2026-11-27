"""Translation-assisted retrieval. This is not Sanskrit-only model improvement."""
import hashlib
import json
import re
import numpy as np
from .multilingual import fingerprint, token_windows, passage_ranking
from .errors import RetrievalUnavailable

VERSION = 'attributed-translation-rrf-v1'


def lexical_tokens(text):
    return re.findall(r"\w+", text.casefold())


def fuse(rankings, weights, k=60, limit=10):
    if len(rankings) != len(weights) or any(w < 0 for w in weights) or k <= 0:
        raise ValueError('Invalid fusion configuration')
    scores = {}
    for ranking, weight in zip(rankings, weights):
        if weight == 0:
            continue
        for rank, pid in enumerate(dict.fromkeys(ranking), 1):
            scores[pid] = scores.get(pid, 0.) + weight / (k + rank)
    return sorted(scores, key=lambda pid: (-scores[pid], pid))[:limit]


def validate_questions(dataset, judgments, ids):
    seen = set()
    for q in dataset['questions']:
        if q['id'] in seen or q['split'] not in ('dev', 'test', 'unsupported') or not q['query'].strip():
            raise ValueError('Invalid or duplicate question')
        seen.add(q['id'])
        labels = judgments.get(q['id'], {})
        if any(pid not in ids or type(grade) is not int or grade not in (0,1,2) for pid,grade in labels.items()):
            raise ValueError('Invalid relevance judgment')
        if q['split'] == 'unsupported' and any(labels.values()):
            raise ValueError('Unsupported query cannot have positive labels')
    if set(judgments) - seen:
        raise ValueError('Judgment references unknown question')


class TranslationIndex:
    def __init__(self, directory, model, rows):
        from rank_bm25 import BM25Okapi
        self.model, self.rows = model, rows
        path = directory/'translation-manifest.json'
        if not path.exists():
            raise RetrievalUnavailable('Translation index missing. Run scripts/semantic_benchmark.py build.')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest['version'] != VERSION or manifest['fingerprint'] != fingerprint(directory):
            raise RetrievalUnavailable('Translation index stale; rebuild it.')
        for name, digest in manifest['files'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
                raise RetrievalUnavailable('Translation index integrity check failed.')
        self.chunks = json.loads((directory/'translation-chunks.json').read_text(encoding='utf-8'))
        self.vectors = np.load(directory/'translation-vectors.npy', allow_pickle=False)
        if len(self.chunks) != len(self.vectors) or not np.isfinite(self.vectors).all():
            raise RetrievalUnavailable('Invalid translation vectors.')
        self.bm25 = BM25Okapi([lexical_tokens(r['english']) for r in rows])

    def rankings(self, query, limit=100):
        windows = token_windows(query, self.model.tokenizer)
        vectors = self.model.encode([w['text'] for w in windows], normalize_embeddings=True)
        dense = passage_ranking(vectors, self.vectors, self.chunks, limit)
        scores = self.bm25.get_scores(lexical_tokens(query))
        lexical = sorted(range(len(scores)), key=lambda i: (-scores[i], self.rows[i]['id']))[:limit]
        return [h['passage_id'] for h in dense], [self.rows[i]['id'] for i in lexical if scores[i] > 0]

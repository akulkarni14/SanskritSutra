"""Auditable training-only mining and projection objectives."""
import numpy as np
import torch
from torch.nn import functional as F


def mine_negatives(queries, documents, max_english_similarity=.90, max_sanskrit_similarity=.98):
    """Cosine-nearest nonpositive; filter near duplicates in either language.

    Inputs must be normalized and belong only to the training split. Exclusions
    reduce, but cannot eliminate, unjudged false negatives.
    """
    if queries.shape != documents.shape or len(queries) < 2:
        raise ValueError('Need aligned training vectors')
    chosen = []
    for start in range(0, len(queries), 128):
        scores = queries[start:start+128] @ documents.T
        for offset, score in enumerate(scores):
            i = start + offset
            candidates = np.argsort(-score, kind='stable')
            valid = candidates[(candidates != i) &
                ((queries[candidates] @ queries[i]) < max_english_similarity) &
                ((documents[candidates] @ documents[i]) < max_sanskrit_similarity)]
            if not len(valid):
                raise ValueError(f'No safe negative candidate for training row {i}')
            chosen.append(int(valid[0]))
    return np.asarray(chosen, dtype=np.int64)


def projection_loss(query, positive, negative=None, positive_ids=None, negative_ids=None, temperature=.05):
    if query.shape != positive.shape or len(query) < 2 or temperature <= 0:
        raise ValueError('Need aligned batches and positive temperature')
    q, p = F.normalize(query, dim=1), F.normalize(positive, dim=1)
    logits = q @ p.T / temperature
    labels = torch.arange(len(q), device=q.device)
    forward = logits
    if negative is not None:
        if positive_ids is None or negative_ids is None or negative.shape != positive.shape:
            raise ValueError('Negative vectors require aligned IDs')
        extra = q @ F.normalize(negative, dim=1).T / temperature
        # Negatives already represented in the batch must not appear twice,
        # especially when one is another query's known positive.
        duplicate = torch.isin(negative_ids, positive_ids)
        extra = extra.masked_fill(duplicate.unsqueeze(0), float('-inf'))
        forward = torch.cat([logits, extra], dim=1)
    return (F.cross_entropy(forward, labels) + F.cross_entropy(logits.T, labels)) / 2


def summarize_seeds(runs):
    if len(runs) < 2:
        raise ValueError('Need at least two seeds')
    keys = runs[0]['metrics'].keys()
    return {k: {'mean': float(np.mean([r['metrics'][k] for r in runs])),
                'sample_std': float(np.std([r['metrics'][k] for r in runs], ddof=1))} for k in keys}

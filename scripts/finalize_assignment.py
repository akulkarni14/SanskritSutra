"""Export an evidence-backed submission report and reload-check the trained model."""
import hashlib
import json
import shutil
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from fastapi.testclient import TestClient
from app.config import ROOT, ASSIGNMENT_RUN
from app.main import create_app
from app.artifacts import export_json
from train_encoder import ranked


def main():
    torch.set_num_threads(4)
    directory = ASSIGNMENT_RUN
    saved = json.loads((directory / 'results.json').read_text(encoding='utf-8'))
    docs = json.loads((directory / 'documents.json').read_text(encoding='utf-8'))
    by_id = {r['id']: r for r in docs}
    queries = [by_id[i] for i in saved['query_ids']]
    model = SentenceTransformer(str(directory / 'model'), device='cpu', local_files_only=True)
    vectors = np.load(directory / 'documents.npy')
    sample = model.encode([r['sanskrit'] for r in docs[:32]], normalize_embeddings=True)
    assert np.allclose(sample, vectors[:32], atol=2e-5)
    encoded = model.encode([r['english'] for r in queries], normalize_embeddings=True)
    actual = ranked(encoded, vectors, docs, queries)
    assert actual['metrics'] == saved['results']['trained_dense']['metrics']
    assert saved['encoder_weight_change_l2'] > 0
    with TestClient(create_app()) as client:
        assert client.get('/api/health').status_code == 200
        summary = client.get('/api/option2/summary').json()
        assert summary['evaluated_queries'] == len(queries)
        response = client.post('/api/option2/search', json={'query': queries[0]['english'], 'limit': 5})
        assert response.status_code == 200
        sample_output = response.json()
        assert [r['id'] for r in sample_output['results']] == actual['queries'][0]['retrieved'][:5]
    output = ROOT / 'research/option2-encoder'
    output.mkdir(parents=True, exist_ok=True)
    for name in ('results.json', 'protocol.json'):
        export_json(directory / name, output / name)
    def write(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    write('sample-output.json', sample_output)
    write('verification.json', {'checkpoint_reloaded': True, 'sample_document_vectors_checked': 32,
          'queries_recomputed': len(queries), 'metrics_reproduced': actual['metrics'], 'api_search_matches': True})
    write('checkpoint-manifest.json', {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (directory/'model').rglob('*') if p.is_file()})
    failures = [r for r in actual['queries'] if r['metrics']['recall@10'] == 0]
    write('error-analysis.json', [{'query': r['query'], 'expected': by_id[r['id']],
          'top_retrieved': by_id[r['retrieved'][0]], 'review_status': 'unreviewed'} for r in failures[:20]])
    lines = ['# Option 2: final encoder experiment', '', '## Abstract', '',
        'This bounded experiment adapts multilingual MiniLM for Sanskrit–English retrieval. '
        'The measured method comparisons and training device are recorded below; outcomes may differ across runtimes. '
        'Retrieval metrics do not establish a reliable scholarly QA system.', '',
        '## Research question and source', '',
        'Does contrastive adaptation improve aligned English-to-Sanskrit retrieval? Itihāsa provides parallel epic passages. '
        'The pinned author dataset card declares Apache-2.0; the GitHub repository does not itself contain a licence file. '
        'See data/manifests/itihasa.json and research/option2/licence-card.md for the exact evidence and attribution. '
        'English translations are attributed upstream to M. N. Dutt. Dataset line IDs are not verse references.', '',
        '## Experimental design', '',
        f"Training: 1,024 pairs; validation: 128 pairs; test: {len(queries)} translation queries against {len(docs):,} Sanskrit candidates. "
        'Upstream splits are preserved; exact duplicates are removed before seeded sampling. '
        'The 256 previously inspected pilot queries are excluded from this expanded test query set. '
        'The protocol was written before training. Near duplicates and model-pretraining contamination remain possible.', '',
        f"Model: `{saved['base_model']}` at `{saved['revision']}`. 384 dimensions, max 128 tokens, normalized cosine/FAISS IndexFlatIP. "
        f"Only the final transformer block is trainable ({saved['trainable_parameters']:,} parameters). "
        'Symmetric InfoNCE uses in-batch negatives, temperature 0.05, batch 16, AdamW learning rate 2e-5, weight decay 0.01, gradient clipping 1.0, seed 42, three epochs. '
        f"Validation MRR@10 selects epoch {saved['selected_epoch']}. Encoder weight-change L2: {saved['encoder_weight_change_l2']:.6f}. "
        f"Total experiment time: {saved['seconds']:.1f} seconds. Device: {saved['config']['device']}. "
        'The projection comparator uses the same train/dev pairs, previously selected without these new test queries. '
        'BM25 uses normalized surface tokens, not a bilingual lexicon; hybrid uses RRF k=60 on the top ten from BM25 and trained dense.', '',
        '## Metrics and actual results', '',
        'One aligned positive per query. Recall measures inclusion; MRR rewards the first relevant rank; nDCG discounts ranked relevance. '
        'Other valid passages are unjudged. These metrics do not evaluate generated answers.', '',
        '| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |',
        '|---|---:|---:|---:|---:|']
    for name, result in saved['results'].items():
        lines.append('| '+name+' | '+' | '.join(f"{result['metrics'][k]:.6f}" for k in ('recall@5','recall@10','mrr@10','ndcg@10'))+' |')
    lines += ['', 'The projection baseline is stronger than last-block training in this run. '
        'There is no statistical significance or general superiority claim. The original 256-candidate pilot scores are not directly comparable with this larger candidate pool.', '',
        '## Script mismatch and error analysis', '']
    for name, result in saved['script_diagnostics'].items():
        lines.append(f"- {name}: Recall@10 {result['metrics']['recall@10']:.6f}, MRR@10 {result['metrics']['mrr@10']:.6f} (64 surface-lookup queries; not semantic questions).")
    lines += ['', f"{len(failures)} of {len(queries)} aligned positives are absent from the trained model’s top ten. "
        'error-analysis.json contains 20 actual failures with expected and top retrieved texts for inspection; no expert labeling is claimed. '
        'Likely contributors include the much larger distractor pool, script/tokenization mismatch, truncated passages, limited training data, and imperfect alignments. '
        'These are hypotheses, not measured causal attributions. Per-split truncation counts are in results.json.', '',
        '## RAG and limitations', '',
        'The frontend retrieves first and optionally calls locally installed Ollama. Citation IDs are checked against supplied evidence. '
        'A conservative lexical evidence gate can abstain, but is not a calibrated semantic-confidence detector. '
        'The generator is not fine-tuned; retrieval metrics do not establish answer faithfulness. '
        'This encoder experiment uses translation queries and a single training seed.', '',
        '## Future work', '',
        'Review alignment and relevance labels, collect independent questions, audit near duplicates, '
        'compare multiple seeds and more training data, and test hard negatives and additional trainable blocks. '
        'Do not tune on this now-inspected test set.', '']
    (output/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Verified saved checkpoint, 512 query metrics, 32 document vectors and actual API retrieval; exported report and samples.')


if __name__ == '__main__':
    main()

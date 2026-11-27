"""Reload, verify and report the study without modifying prior experiments."""
import json
import importlib.metadata
import platform
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from fastapi.testclient import TestClient
from app.config import ROOT, STORAGE
from app.main import create_app
from app.research_extensions import summarize_seeds
from train_encoder import ranked, write


def main():
    torch.set_num_threads(4)
    directory=STORAGE/'option2-study';output=ROOT/'research/option2-study'
    result=json.loads((directory/'results.json').read_text(encoding='utf-8'))
    docs=json.loads((directory/'documents.json').read_text(encoding='utf-8'))
    by_id={r['id']:r for r in docs}
    queries=[by_id[pid] for pid in result['protocol']['query_ids']]
    selected=next(r for r in result['runs'] if r['name']==result['selected'])
    model=SentenceTransformer(str(directory/'model'),local_files_only=True,device='cpu')
    vectors=np.load(directory/'documents.npy')
    assert np.allclose(model.encode([r['sanskrit'] for r in docs[:32]],normalize_embeddings=True),vectors[:32],atol=2e-5)
    actual=ranked(model.encode([r['english'] for r in queries],normalize_embeddings=True),vectors,docs,queries)
    assert actual['metrics']==selected['metrics']
    for arm,aggregate in result['aggregate'].items():
        assert summarize_seeds([r for r in result['runs'] if r['arm']==arm])==aggregate
    with TestClient(create_app()) as client:
        summary=client.get('/api/option2/study').json()
        assert summary['selected']==result['selected']
        response=client.post('/api/option2/study/search',json={'query':queries[0]['english'],'limit':5})
        assert response.status_code==200,response.text
        sample=response.json()
        assert [r['id'] for r in sample['results']]==actual['queries'][0]['retrieved'][:5]
    write(output/'sample-output.json',sample)
    write(output/'verification-environment.json',{'python':platform.python_version(),
        'platform':platform.platform(),'libraries':{p:importlib.metadata.version(p) for p in
        ('torch','sentence-transformers','numpy','faiss-cpu','fastapi')}})
    write(output/'verification.json',{'document_vectors_checked':32,'query_metrics_reproduced':512,'aggregate_reproduced':True,'api_rankings_match':True})
    paired={}
    for name,a,b in [('more_data','large_inbatch','small_inbatch'),('hard_negatives','large_hard_negative','large_inbatch')]:
        differences=[]
        for seed in result['protocol']['seeds']:
            first=next(r for r in result['runs'] if r['arm']==a and r['seed']==seed)
            second=next(r for r in result['runs'] if r['arm']==b and r['seed']==seed)
            differences.append({'seed':seed,'metrics':{k:first['metrics'][k]-second['metrics'][k] for k in first['metrics']}})
        paired[name]={'differences':differences,'summary':summarize_seeds(differences)}
    write(output/'paired-differences.json',paired)
    lines=['# Optional improvements: controlled three-seed study','','## Design','',
        'Three identity-initialized projection-training arms vary training data size and hard negatives. '
        'The multilingual encoder stays frozen: the earlier experiment found projection adaptation stronger than last-block training. '
        'That encoder checkpoint and its report remain unchanged. This study uses 1,024 or 4,096 train pairs, 512 dev pairs, '
        'and 512 fresh English translation queries against 11,694 Sanskrit test candidates. '
        'All 768 previously inspected query IDs are excluded. Upstream splits, exact deduplication and seed-42 sampling are unchanged.', '',
        'Each arm uses seeds 42, 43 and 44, 20 epochs, batch 32, AdamW learning rate .001, weight decay .01 and temperature .05. '
        'The shared 384×384 bias-free projection starts at identity. Maximum token length is 128. '
        'Each checkpoint is selected by dev MRR@10; a candidate is selected across all runs by that same dev criterion '
        'before test scoring. This repeated dev selection can be optimistic. Protocol and individual histories are exported.', '',
        'Hard negatives are mined exclusively among training records with base cosine similarity. '
        'Self matches and near duplicates (English cosine ≥.90 or Sanskrit cosine ≥.98) are excluded. '
        'The forward contrastive denominator includes the mined negatives; the reverse direction uses in-batch negatives. '
        'Negatives already present in a batch are masked to avoid duplicating known positives. '
        'Similarity filters do not prove irrelevance: these negatives remain unjudged.', '',
        '## Actual results', '', '| Arm | Recall@5 mean ± SD | Recall@10 mean ± SD | MRR@10 mean ± SD | nDCG@10 mean ± SD |',
        '|---|---:|---:|---:|---:|']
    for arm,values in result['aggregate'].items():
        lines.append('| '+arm+' | '+' | '.join(f"{values[k]['mean']:.6f} ± {values[k]['sample_std']:.6f}" for k in ('recall@5','recall@10','mrr@10','ndcg@10'))+' |')
    lines+=['',f"Pretrained baseline on these same queries: {result['base']['metrics']}. "
        f"Original projection on these same queries: {result['original_projection']['metrics']}.", '',
        f"Validation-selected candidate: **{result['selected']}**, epoch {selected['selected_epoch']}; test metrics: {selected['metrics']}.", '',
        'More training pairs improved mean retrieval in this study. Mined hard negatives underperformed the larger in-batch arm. '
        'No significance claim is made. SD is sample standard deviation over only three seeds, not a confidence interval. '
        'Paired seed differences are exported separately. Fixed splits mean this measures training-order variability, not dataset-sampling variability. '
        'The prior reports used different query sets, so their numbers must not be compared directly. '
        'The larger-data arm also takes more optimizer steps at the same epoch count; this is not an equal-compute ablation.', '',
        '## Limitations', '',
        'The query text remains an upstream translation, not an independently authored natural-language question. '
        'One aligned positive does not establish exhaustive relevance across the corpus.', '',
        'The stronger candidate can be tried at `/study`; the original Retrieval page intentionally preserves the encoder experiment. '
        'Neither model is a reliable general Sanskrit QA system. No new dataset licence or source was introduced: '
        'the pinned Itihāsa author card declares Apache-2.0; source attribution and licence evidence remain in the submission.', '',
        f"Experiment wall time: {result['seconds']:.1f} seconds on CPU. Verification reloaded the selected checkpoint, "
        'matched 32 document vectors, reproduced all 512 query metrics and checked the actual study-search API.', '',
        '## Next work', '',
        'Investigate false-negative labels, author independent questions, '
        'and use a new held-out evaluation before further tuning. Run the notebooks on the assignment Colab hardware if required.', '']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Study checkpoint, all 512 query metrics, seed aggregates and study API verified. Report exported.')


if __name__=='__main__':main()

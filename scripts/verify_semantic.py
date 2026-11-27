"""Recompute frozen metrics and test actual API rankings; no paid calls."""
import json
import argparse
import numpy as np
import torch
from fastapi.testclient import TestClient
from app.config import ROOT, STORAGE
from app.main import app
from app.evaluation import metrics
from app.semantic_search import fuse
from semantic_benchmark import write, digest

def main():
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=type(ROOT),default=ROOT/'research/semantic')
    output=parser.parse_args().results
    saved=json.loads((output/'results.json').read_text(encoding='utf-8'))
    labels=json.loads((ROOT/'data/semantic/judgments.json').read_text(encoding='utf-8'))['judgments']
    selection=saved['selection']
    assert selection['question_sha256']==digest(ROOT/'data/semantic/questions.json')
    assert selection['judgment_sha256']==digest(ROOT/'data/semantic/judgments.json')
    pool=json.loads((output/'pool.json').read_text(encoding='utf-8'))
    from app.multilingual import fingerprint
    assert pool['fingerprint']==fingerprint(STORAGE/'option2-encoder-v2'), 'Runtime checkpoint differs; use a new experiment directory'
    for split in ('dev','test'):
        for name,result in saved[split].items():
            for row in result['queries']:
                assert metrics(row['retrieved'],labels[row['id']])==row['metrics']
            for key,value in result['metrics'].items():
                assert np.isclose(value,np.mean([r['metrics'][key] for r in result['queries']]))
    api_rows=[]
    with TestClient(app) as client:
        for row in saved['test'][selection['selected']]['queries']:
            response=client.post('/api/option2/search',json={'query':row['query'],'passage_mode':'bilingual','limit':10})
            assert response.status_code==200,response.text
            actual=response.json()
            assert [r['id'] for r in actual['results']]==row['retrieved']
            assert all(r['sanskrit'] and r['english'] and '#L' in r['source_url'] for r in actual['results'])
            api_rows.append({'id':row['id'],'rankings_match':True})
        assert client.post('/api/option2/search',json={'query':'धर्म','passage_mode':'bilingual'}).status_code==422
    # Read-only verification of original text windows and loaded vectors.
    directory=STORAGE/'option2-encoder-v2'
    chunks=json.loads((directory/'translation-chunks.json').read_text(encoding='utf-8'))
    docs={r['id']:r for r in json.loads((directory/'documents.json').read_text(encoding='utf-8'))}
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(str(directory/'model'),local_files_only=True,device='cpu')
    for chunk in chunks:
        assert chunk['text']==docs[chunk['passage_id']]['english'][chunk['start']:chunk['end']]
        assert len(model.tokenizer(chunk['text'])['input_ids'])<=128
    vectors=np.load(directory/'translation-vectors.npy',allow_pickle=False)
    actual=model.encode([c['text'] for c in chunks[:32]],normalize_embeddings=True)
    assert np.allclose(actual,vectors[:32],atol=1e-5)
    result={'api_test_queries':api_rows,'saved_metrics_recomputed':True,'translation_windows_checked':len(chunks),
            'reloaded_vectors_checked':32,'candidate_count':len(docs),
            'note':'Original translation-query benchmark intentionally not used to claim improvement: indexing English translations would give exact-query leakage.'}
    write(output/'verification.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

"""Frozen protocol: data-size and hard-negative ablations across three seeds.

No hyperparameter selection from test scores. Existing experiments stay intact.
"""
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, models
from app.config import ROOT, STORAGE, MODEL, REVISION
from app.embedding_assignment import prepare, load_rows
from app.research_extensions import mine_negatives, projection_loss, summarize_seeds
from train_encoder import ranked, write


def main():
    output = STORAGE/'option2-study'
    if output.exists():
        raise ValueError('Study exists; preserve it. Choose a versioned output before a new study.')
    data_path = ROOT/'data/option2-study'
    if not (data_path/'manifest.json').exists():
        prepare(ROOT/'data/raw/itihasa', data_path, (4096,512,20000), seed=42)
    manifest = json.loads((data_path/'manifest.json').read_text(encoding='utf-8'))
    rows = {s:load_rows(data_path/f'{s}.jsonl') for s in ('train','dev','test')}
    for split in rows:
        assert hashlib.sha256((data_path/f'{split}.jsonl').read_bytes()).hexdigest() == manifest['files'][split]['sha256']
    old = [json.loads((STORAGE/p/'results.json').read_text(encoding='utf-8')) for p in ('option2-run','option2-encoder-v2')]
    excluded = {q['id'] for r in old for q in r['results']['trained_dense']['queries']}
    queries = [r for r in rows['test'] if r['id'] not in excluded][:512]
    assert len(queries) == 512
    arms = {'small_inbatch': {'pairs':1024,'hard_negatives':False},
            'large_inbatch': {'pairs':4096,'hard_negatives':False},
            'large_hard_negative': {'pairs':4096,'hard_negatives':True}}
    protocol = {'timestamp':datetime.now(timezone.utc).isoformat(), 'query_ids':[r['id'] for r in queries],
        'excluded_prior_queries':sorted(excluded), 'arms':arms, 'seeds':[42,43,44],
        'epochs':20, 'batch_size':32, 'learning_rate':.001, 'temperature':.05,
        'selection':'checkpoint and deployment candidate selected by dev MRR@10 only',
        'dataset':manifest, 'model':MODEL, 'revision':REVISION,
        'negative_mining':'training-only base cosine; exclude self and English cosine >=.90 or Sanskrit cosine >=.98',
        'max_seq_length':128, 'device':'cpu', 'representation':'384x384 identity-initialized shared projection; frozen encoder'}
    output.mkdir(parents=True)
    write(output/'protocol.json',protocol)
    started=time.monotonic(); torch.set_num_threads(4)
    model=SentenceTransformer(MODEL,revision=REVISION,cache_folder=str(STORAGE/'models'),local_files_only=True,device='cpu')
    model.max_seq_length=128
    def encode(texts):
        return model.encode(texts,batch_size=32,normalize_embeddings=True,show_progress_bar=False)
    vectors={}
    for split in ('train','dev','test'):
        print('Encoding',split,len(rows[split]),flush=True)
        vectors[split]={lang:encode([r[lang] for r in rows[split]]) for lang in ('english','sanskrit') if split!='test' or lang=='sanskrit'}
    test_q=encode([r['english'] for r in queries])
    print('Mining training-only negatives',flush=True)
    negatives=mine_negatives(vectors['train']['english'],vectors['train']['sanskrit'])
    write(output/'mined-negatives.json',[{'query_id':r['id'],'positive_id':r['id'],
        'negative_id':rows['train'][int(j)]['id'],'review_status':'automatically-mined-unjudged'} for r,j in zip(rows['train'],negatives)])
    train_q=torch.tensor(vectors['train']['english']); train_d=torch.tensor(vectors['train']['sanskrit'])
    runs=[]; selected=None; best_dev=-1
    def project(v,w):
        p=v@w.T
        return p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    for arm,config in arms.items():
        for seed in protocol['seeds']:
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            layer=torch.nn.Linear(384,384,bias=False)
            with torch.no_grad(): layer.weight.copy_(torch.eye(384))
            optimizer=torch.optim.AdamW(layer.parameters(),lr=.001,weight_decay=.01)
            best=-1; history=[]; weights=None; selected_epoch=None
            for epoch in range(20):
                order=torch.randperm(config['pairs']); losses=[]
                for batch in order.split(32):
                    q,p=layer(train_q[batch]),layer(train_d[batch])
                    n=torch.tensor(negatives[batch.numpy()]) if config['hard_negatives'] else None
                    loss=projection_loss(q,p,layer(train_d[n]) if n is not None else None,batch,n)
                    optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
                w=layer.weight.detach().numpy().copy()
                dev=ranked(project(vectors['dev']['english'],w),project(vectors['dev']['sanskrit'],w),rows['dev'],rows['dev'])['metrics']
                history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'dev':dev})
                if dev['mrr@10']>best:
                    best=dev['mrr@10'];weights=w;selected_epoch=epoch+1
            name=f'{arm}-seed{seed}'
            np.save(output/f'{name}.npy',weights)
            run={'name':name,'arm':arm,'seed':seed,'selected_epoch':selected_epoch,'best_dev_mrr':best,'history':history}
            runs.append(run)
            if best>best_dev: best_dev=best;selected=name
            write(output/'training-progress.json',runs)
            print(name,'dev MRR',best,'epoch',selected_epoch,flush=True)
    # Freeze selected candidate before ANY test scoring.
    write(output/'selection.json',{'selected':selected,'criterion':'dev MRR@10','value':best_dev})
    print('All training finished; evaluating fixed fresh test queries',flush=True)
    base=ranked(test_q,vectors['test']['sanskrit'],rows['test'],queries)
    for run in runs:
        w=np.load(output/f"{run['name']}.npy")
        result=ranked(project(test_q,w),project(vectors['test']['sanskrit'],w),rows['test'],queries)
        run['metrics']=result['metrics'];run['queries']=result['queries']
    aggregate={arm:summarize_seeds([r for r in runs if r['arm']==arm]) for arm in arms}
    # All baselines are rescored on the same fresh query set, not old pilot scores.
    from safetensors.torch import load_file
    pilot=load_file(str(STORAGE/'option2-run/model/2_Dense/model.safetensors'))['linear.weight'].numpy()
    original_projection=ranked(project(test_q,pilot),project(vectors['test']['sanskrit'],pilot),rows['test'],queries)
    chosen=next(r for r in runs if r['name']==selected)
    w=np.load(output/f'{selected}.npy')
    adapter=models.Dense(384,384,bias=False,activation_function=torch.nn.Identity())
    with torch.no_grad():adapter.linear.weight.copy_(torch.tensor(w))
    model.add_module('projection',adapter);model.add_module('normalize',models.Normalize())
    model.save(str(output/'model'))
    np.save(output/'documents.npy',project(vectors['test']['sanskrit'],w));write(output/'documents.json',rows['test'])
    result={'protocol':protocol,'selected':selected,'runs':runs,'aggregate':aggregate,
        'base':base,'original_projection':original_projection,'seconds':time.monotonic()-started,
        'candidate_count':len(rows['test']),'evaluated_queries':len(queries),
        'limitations':['Three seeds only; sample std is not a confidence interval',
            'Same fixed data across seeds; measures training-order variability, not dataset variability',
            'Mined negatives are unjudged; near-duplicate filters do not prove irrelevance',
            'Proxy translation queries, not human-reviewed questions',
            'Development set reused for checkpoint and candidate selection; possible selection optimism',
            'No statistical significance or general performance claim']}
    write(output/'results.json',result)
    report=ROOT/'research/option2-study';report.mkdir(parents=True,exist_ok=True)
    for file in ('results.json','protocol.json','selection.json','mined-negatives.json'):
        (report/file).write_bytes((output/file).read_bytes())
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':main()

"""Build local translation windows, freeze annotation pools, evaluate dev-selected RRF."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from app.config import ROOT, STORAGE
from app.multilingual import fingerprint, token_windows, passage_ranking
from app.semantic_search import VERSION, TranslationIndex, fuse, validate_questions
from app.evaluation import metrics

OUT = ROOT/'research/semantic'
DATA = ROOT/'data/semantic'
DIRECTORY = STORAGE/'option2-encoder-v2'

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['build','pool','evaluate','configure'])
    parser.add_argument('--output', type=type(ROOT), default=OUT, help='Versioned experiment directory; never overwrite completed results')
    args = parser.parse_args()
    OUT = args.output
    torch.set_num_threads(4)
    rows = json.loads((DIRECTORY/'documents.json').read_text(encoding='utf-8'))
    dataset = json.loads((DATA/'questions.json').read_text(encoding='utf-8'))
    if args.stage == 'configure':
        selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
        if selection['question_sha256'] != digest(DATA/'questions.json') or selection['judgment_sha256'] != digest(DATA/'judgments.json'):
            raise ValueError('Saved selection does not match the benchmark')
        write(DIRECTORY/'semantic-selection.json',selection)
        print('Restored saved development-selected configuration. No new experiment claimed.')
        return
    if args.stage == 'evaluate':
        if (OUT/'results.json').exists():
            raise ValueError('Preserve completed results; version the experiment before rerunning.')
        frozen = json.loads((OUT/'pool.json').read_text(encoding='utf-8'))
        assert frozen['question_sha256'] == digest(DATA/'questions.json')
        assert frozen['fingerprint'] == fingerprint(DIRECTORY)
        labels = json.loads((DATA/'judgments.json').read_text(encoding='utf-8'))
        validate_questions(dataset, labels['judgments'], {r['id'] for r in rows})
        ranking = frozen['rankings']
        configs = {'sanskrit_dense':[1,0,0], 'translation_dense':[0,1,0],
                   'translation_lexical':[0,0,1], 'translation_hybrid':[0,1,1],
                   'bilingual_hybrid':[1,1,1], 'translation_weighted':[1,2,1]}
        def evaluate(weights, split):
            results=[]; excluded=[]
            for q in dataset['questions']:
                if q['split'] != split: continue
                hits=fuse(ranking[q['id']], weights)
                score=metrics(hits, labels['judgments'].get(q['id'], {}))
                if score is None: excluded.append(q['id']); continue
                results.append({**q,'retrieved':hits,'metrics':score,
                    'missed':[p for p,g in labels['judgments'][q['id']].items() if g>0 and p not in hits]})
            mean={k:float(np.mean([r['metrics'][k] for r in results])) for k in results[0]['metrics']} if results else None
            return {'metrics':mean,'queries':results,'excluded':excluded}
        dev={name:evaluate(w,'dev') for name,w in configs.items()}
        selected=max(configs,key=lambda name:dev[name]['metrics']['mrr@10'])
        selection={'selected':selected,'weights':configs[selected],'rrf_k':60,'candidate_depth':100,
                   'criterion':'dev MRR@10 only; ties use declared configuration order',
                   'question_sha256':digest(DATA/'questions.json'),'judgment_sha256':digest(DATA/'judgments.json')}
        write(OUT/'selection.json',selection) # Selection frozen before any test metric computation.
        test={name:evaluate(w,'test') for name,w in configs.items()}
        result={'timestamp':datetime.now(timezone.utc).isoformat(),'version':VERSION,'selection':selection,
                'candidate_count':len(rows),'model_fingerprint':frozen['fingerprint'],'dev':dev,'test':test,
                'unsupported':{'excluded_from_relevance_metrics':['sem-19','sem-20'],
                    'note':'Retrievers always rank candidates; these are not calibrated abstention tests.'},
                'limitations':['AI-authored questions and AI judgments, not independent human evaluation',
                    'Finite pooled judgments are incomplete; unjudged passages counted as nonrelevant for scoring',
                    'Pool combines compared systems and may favor them; no significance claim',
                    'Translation-assisted retrieval uses existing English metadata, not improved Sanskrit-only embeddings',
                    'Small thematic test set; generalization beyond these questions is unverified']}
        write(OUT/'results.json',result)
        write(DIRECTORY/'semantic-selection.json',selection)
        lines=['# Concept-level semantic search diagnostic','',
            'Questions were written before candidate inspection; they are AI-authored and AI-judged, not human-validated. No questions or relevance labels were used for gradient training. Configuration selected on six development questions only.', '',
            '| Method | Test Recall@5 | Test Recall@10 | Test MRR@10 | Test nDCG@10 |',
            '|---|---:|---:|---:|---:|']
        for name,r in test.items():
            m=r['metrics']; lines.append('| '+name+' | '+' | '.join(f'{m[k]:.4f}' for k in ('recall@5','recall@10','mrr@10','ndcg@10'))+' |')
        lines += ['',f'Dev-selected deployment: **{selected}**.', '', '## Failure analysis']
        for q in test[selected]['queries']:
            if q['missed']: lines.append(f"- {q['id']}: {len(q['missed'])} judged relevant passages outside top 10; see saved rankings and judgment rationales.")
        lines += ['', '## Limits'] + ['- '+s for s in result['limitations']]
        (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(json.dumps({'selected':selected,'dev':{n:r['metrics'] for n,r in dev.items()},'test':{n:r['metrics'] for n,r in test.items()}},indent=2))
        return
    model=SentenceTransformer(str(DIRECTORY/'model'),local_files_only=True,device='cpu')
    if args.stage == 'build':
        chunks=[dict(w,passage_id=r['id']) for r in rows for w in token_windows(r['english'],model.tokenizer)]
        print('Encoding attributed English translation windows:',len(chunks),flush=True)
        vectors=model.encode([w['text'] for w in chunks],batch_size=32,normalize_embeddings=True,show_progress_bar=False)
        write(DIRECTORY/'translation-chunks.json',chunks)
        np.save(DIRECTORY/'translation-vectors.npy',vectors)
        write(DIRECTORY/'translation-manifest.json',{'version':VERSION,'fingerprint':fingerprint(DIRECTORY),
              'max_tokens':128,'overlap_tokens':24,'windows':len(chunks),'passages':len(rows),
              'files':{f:digest(DIRECTORY/f) for f in ('translation-chunks.json','translation-vectors.npy')}})
        print('Index built',flush=True);return
    if (OUT/'pool.json').exists():raise ValueError('Annotation pool already frozen.')
    translation=TranslationIndex(DIRECTORY,model,rows)
    chunks=json.loads((DIRECTORY/'chunks.json').read_text(encoding='utf-8'))
    vectors=np.load(DIRECTORY/'chunk-vectors.npy',allow_pickle=False)
    rankings={};pool={};by_id={r['id']:r for r in rows}
    for q in dataset['questions']:
        encoded=model.encode([w['text'] for w in token_windows(q['query'],model.tokenizer)],normalize_embeddings=True)
        sanskrit=[r['passage_id'] for r in passage_ranking(encoded,vectors,chunks,100)]
        dense,lexical=translation.rankings(q['query'])
        rankings[q['id']]=[sanskrit,dense,lexical]
        ids=sorted(set(sanskrit[:3]+dense[:5]+lexical[:5]))
        pool[q['id']]=[{'id':pid,'english':by_id[pid]['english'],'sanskrit':by_id[pid]['sanskrit']} for pid in ids]
    write(OUT/'pool.json',{'question_sha256':digest(DATA/'questions.json'),'fingerprint':fingerprint(DIRECTORY),
          'rankings':rankings,'pool':pool,'policy':'Union of Sanskrit top3, translation dense top5, English BM25 top5; blind IDs sorted before review'})
    print('Frozen question and candidate pool.',flush=True)

if __name__=='__main__':main()

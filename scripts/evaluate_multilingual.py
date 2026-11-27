"""Build token-window indexes and evaluate fixed, previously uninspected queries."""
import json
import argparse
from datetime import datetime,timezone
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from indic_transliteration import sanscript
from app.config import ROOT,STORAGE
from app.multilingual import VERSION,normalize_query,token_windows,passage_ranking,fingerprint
from train_encoder import ranked,aggregate,write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-only',action='store_true',help='Rebuild indexes without modifying saved research results')
    parser.add_argument('--models',nargs='+',choices=['option2-encoder-v2','option2-study'],default=['option2-encoder-v2','option2-study'])
    parser.add_argument('--output',type=type(ROOT),default=ROOT/'research/multilingual')
    args=parser.parse_args();output=args.output
    if (output/'results.json').exists() and not args.build_only:raise ValueError('Preserve the completed evaluation; use --output or --build-only')
    docs=json.loads((STORAGE/'option2-encoder-v2/documents.json').read_text(encoding='utf-8'))
    excluded=set()
    for name in (() if args.build_only else ('option2-run','option2-encoder-v2')):
        r=json.loads((STORAGE/name/'results.json').read_text(encoding='utf-8'))
        excluded.update(q['id'] for q in r['results']['trained_dense']['queries'])
    if not args.build_only:
        study=json.loads((STORAGE/'option2-study/results.json').read_text(encoding='utf-8'))
        excluded.update(study['protocol']['query_ids'])
    queries=[r for r in docs if r['id'] not in excluded][:512]
    assert len(queries)==512
    protocol={'timestamp':datetime.now(timezone.utc).isoformat(),'version':VERSION,'query_ids':[r['id'] for r in queries],
        'excluded_prior_queries':sorted(excluded),'max_tokens':128,'overlap_tokens':24,
        'aggregation':'maximum cosine across query and source windows; unique passage IDs',
        'selection':'fixed policy, no tuning on these test scores','iast':'explicit mode; NFC, lowercase, ṁ→ṃ, indic-transliteration IAST→Devanagari'}
    if not args.build_only:write(output/'protocol.json',protocol)
    torch.set_num_threads(4);results={}
    for name in args.models:
        directory=STORAGE/name
        model=SentenceTransformer(str(directory/'model'),local_files_only=True,device='cpu')
        assert model.max_seq_length==128
        tokenizer=model.tokenizer
        chunks=[];long_ids=set()
        for row in docs:
            windows=token_windows(row['sanskrit'],tokenizer)
            if len(windows)>1:long_ids.add(row['id'])
            for w in windows:chunks.append({**w,'passage_id':row['id']})
        print(name,'encoding',len(chunks),'windows;',len(long_ids),'long passages',flush=True)
        vectors=model.encode([c['text'] for c in chunks],batch_size=32,normalize_embeddings=True,show_progress_bar=False)
        original=np.load(directory/'documents.npy')
        np.save(directory/'chunk-vectors.npy',vectors)
        write(directory/'chunks.json',chunks)
        manifest={'version':VERSION,'fingerprint':fingerprint(directory),'max_tokens':128,'overlap_tokens':24,
            'passages':len(docs),'chunks':len(chunks),'long_passages':len(long_ids)}
        write(directory/'chunk-manifest.json',manifest)
        if args.build_only:continue
        def chunk_search(text):
            windows=token_windows(text,tokenizer)
            q=model.encode([w['text'] for w in windows],normalize_embeddings=True,show_progress_bar=False)
            return passage_ranking(q,vectors,chunks)
        base=ranked(model.encode([r['english'] for r in queries],normalize_embeddings=True),original,docs,queries)
        chunked_rows=[]
        for row in queries:
            hits=chunk_search(row['english'])
            chunked_rows.append({'id':row['id'],'query':row['english'],'retrieved':[h['passage_id'] for h in hits]})
        chunked=aggregate(chunked_rows,len(docs))
        long_queries={r['id'] for r in queries if r['id'] in long_ids or len(token_windows(r['english'],tokenizer))>1}
        subsets={label:aggregate([q for q in result['queries'] if q['id'] in long_queries],len(docs))
                 for label,result in [('original',base),('chunked',chunked)]} if long_queries else {}
        script_rows=queries[:64]
        iast=[sanscript.transliterate(r['sanskrit'],sanscript.DEVANAGARI,sanscript.IAST) for r in script_rows]
        normalized=[normalize_query(t,'iast') for t in iast]
        raw_iast=ranked(model.encode(iast,normalize_embeddings=True),original,docs,script_rows,iast)
        fixed_iast=ranked(model.encode(normalized,normalize_embeddings=True),original,docs,script_rows,normalized)
        # Passage-tail probes are exact extracted source fragments, not natural semantic queries.
        tail_rows=[r for r in queries if r['id'] in long_ids][:64]
        tails=[token_windows(r['sanskrit'],tokenizer)[-1]['text'] for r in tail_rows]
        tail_original=ranked(model.encode(tails,normalize_embeddings=True),original,docs,tail_rows,tails) if tails else None
        tail_chunked=aggregate([{'id':r['id'],'query':t,'retrieved':[h['passage_id'] for h in chunk_search(t)]}
            for r,t in zip(tail_rows,tails)],len(docs)) if tails else None
        results[name]={'manifest':manifest,'english_original':base,'english_chunked':chunked,
            'long_subset':subsets,'iast_raw':raw_iast,'iast_normalized':fixed_iast,
            'roundtrip_exact':sum(normalize_query(a,'iast')==normalize_query(r['sanskrit']) for a,r in zip(iast,script_rows)),
            'tail_original':tail_original,'tail_chunked':tail_chunked}
        write(output/f'{name}.json',results[name])
        print(name,json.dumps({k:v['metrics'] for k,v in results[name].items() if isinstance(v,dict) and 'metrics' in v}),flush=True)
    if args.build_only:return
    write(output/'results.json',{'protocol':protocol,'models':results,
        'limitations':['IAST and tail tests are source-derived surface lookups, not human semantic judgments',
        'Max-window ranking may favor longer passages and matches only part of a multi-topic query',
        'Explicit IAST mode is required for Roman Sanskrit; auto leaves English unchanged',
        'No new training or model selection was performed in this evaluation']})


if __name__=='__main__':main()

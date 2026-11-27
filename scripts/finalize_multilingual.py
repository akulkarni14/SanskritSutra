"""Audit source coverage, exercise live API conversion, and report actual results."""
import json
from collections import defaultdict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from indic_transliteration import sanscript
from fastapi.testclient import TestClient
from app.config import ROOT,STORAGE
from app.main import create_app
from app.multilingual import token_windows,passage_ranking,fingerprint,normalize_query
from train_encoder import ranked,aggregate,write


def main():
    output=ROOT/'research/multilingual'
    results=json.loads((output/'results.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);audits={}
    with TestClient(create_app()) as client:
        for name, endpoint in [('option2-encoder-v2','/api/option2/search'),('option2-study','/api/option2/study/search')]:
            directory=STORAGE/name
            docs=json.loads((directory/'documents.json').read_text(encoding='utf-8'))
            chunks=json.loads((directory/'chunks.json').read_text(encoding='utf-8'))
            manifest=json.loads((directory/'chunk-manifest.json').read_text(encoding='utf-8'))
            assert manifest['fingerprint']==fingerprint(directory)
            model=SentenceTransformer(str(directory/'model'),device='cpu',local_files_only=True)
            grouped=defaultdict(list)
            for chunk in chunks:grouped[chunk['passage_id']].append(chunk)
            by_id={r['id']:r for r in docs}
            for row in docs:
                windows=grouped[row['id']]
                for w in windows:
                    assert w['text']==row['sanskrit'][w['start']:w['end']]
                    assert len(model.tokenizer(w['text'],add_special_tokens=True,truncation=False)['input_ids'])<=128
                offsets=model.tokenizer(row['sanskrit'],add_special_tokens=False,return_offsets_mapping=True,truncation=False)['offset_mapping']
                assert all(any(w['start']<=a and w['end']>=b for w in windows) for a,b in offsets if b>a)
            vectors=np.load(directory/'chunk-vectors.npy')
            assert np.allclose(model.encode([c['text'] for c in chunks[:32]],normalize_embeddings=True),vectors[:32],atol=2e-5)
            long_rows=[r for r in docs if len(grouped[r['id']])>1]
            tails=[grouped[r['id']][-1]['text'] for r in long_rows]
            q=model.encode(tails,normalize_embeddings=True)
            original=ranked(q,np.load(directory/'documents.npy'),docs,long_rows,tails)
            after=aggregate([{'id':r['id'],'query':t,'retrieved':[h['passage_id'] for h in passage_ranking(v[None,:],vectors,chunks)]}
                for r,t,v in zip(long_rows,tails,q)],len(docs))
            # Source-derived diagnostic over all long passages, not a held-out natural-query benchmark.
            deva=docs[0]['sanskrit']
            roman=sanscript.transliterate(deva,sanscript.DEVANAGARI,sanscript.IAST)
            normalized=normalize_query(roman,'iast')
            a=client.post(endpoint,json={'query':roman,'input_script':'iast','passage_mode':'chunked','limit':5})
            b=client.post(endpoint,json={'query':normalized,'input_script':'auto','passage_mode':'chunked','limit':5})
            assert a.status_code==b.status_code==200,(a.text,b.text)
            assert [r['id'] for r in a.json()['results']]==[r['id'] for r in b.json()['results']]
            assert a.json()['normalized_query']==normalized
            for hit in a.json()['results']:
                excerpt=hit['matched_excerpt']
                assert hit['sanskrit']==by_id[hit['id']]['sanskrit']
                assert hit['sanskrit'][excerpt['start']:excerpt['end']]==excerpt['text']
            audits[name]={'passages_audited':len(docs),'source_token_coverage':'all tokenizer spans covered',
                'all_windows_fit_128':True,'source_text_unchanged':True,'api_iast_devanagari_rankings_equal':True,
                'tail_probe_scope':'all long passages, including previously evaluated IDs; diagnostic only',
                'all_long_tail_original':original,'all_long_tail_chunked':after}
            write(output/f'{name}-sample.json',a.json())
            print(name,'coverage and API passed; tail probes:',len(tails),original['metrics'],after['metrics'],flush=True)
    write(output/'verification.json',audits)
    lines=['# IAST normalization and full-passage retrieval','','## Implementation','',
        'Explicit IAST mode applies NFC, lowercase, ṁ→ṃ and indic-transliteration IAST→Devanagari conversion. '
        'English/Devanagari mode leaves the script unchanged; ambiguous Roman Sanskrit such as karma requires explicit IAST selection. '
        'The API returns the normalized search representation separately from the original query.', '',
        'Long inputs use tokenizer-offset windows with a 128-token total budget (including special tokens) and 24-token overlap. '
        'Each source substring is re-tokenized to enforce that budget. Query and document windows use normalized embeddings. '
        'Passage score is maximum cosine across window pairs; passage IDs are deduplicated. '
        'Original full Sanskrit and translations remain unchanged, and results expose matched source-character offsets. '
        'Checkpoint/document fingerprints prevent use of stale indexes. The original benchmark mode remains available.', '',
        '## Protocol and actual results', '',
        'The policy was fixed before scoring 512 query IDs excluded from the three earlier experiments (1,280 prior IDs). '
        'Candidate pool: 11,694 Sanskrit passages. No model training or test-driven parameter selection was performed. '
        'IAST tests use 64 transliterations of actual Sanskrit records: this is surface lookup, not semantic question answering.', '',
        '| Model | IAST raw R@10 | IAST normalized R@10 | English original R@10 | English windows R@10 |',
        '|---|---:|---:|---:|---:|']
    for name,value in results['models'].items():
        lines.append('| '+name+' | '+' | '.join(f"{value[k]['metrics']['recall@10']:.6f}" for k in
            ('iast_raw','iast_normalized','english_original','english_chunked'))+' |')
    lines+=['','IAST lookup improved in both models. Windowing did not improve aggregate English recall: '
        'encoder recall was unchanged, and the study projection lost one positive from the top ten (73→72 out of 512). '
        'This is a coverage fix, not evidence of universal retrieval improvement. Complete MRR/nDCG and per-query results are exported.', '',
        '## Long-passage audit', '',
        'Both indexes contain 11,812 windows, including 86 multi-window passages. Every source-token span was audited for coverage, '
        'every window fits the encoder budget, and returned excerpts match exact source substrings.', '',
        '| Model | Long-tail probes | Original Recall@10 | Window Recall@10 |',
        '|---|---:|---:|---:|']
    for name,audit in audits.items():
        a,b=audit['all_long_tail_original'],audit['all_long_tail_chunked']
        lines.append(f"| {name} | {a['evaluated_queries']} | {a['metrics']['recall@10']:.6f} | {b['metrics']['recall@10']:.6f} |")
    lines+=['','These probes are exact final-window excerpts from all long passages, including IDs used in previous experiments. '
        'They test tail accessibility, not independent semantic relevance. The initial fixed-query subset has fewer long examples; '
        'its results and counts are separately recorded in results.json.', '',
        '## Use and reproduction', '',
        'On Retrieval or Further study, select Input format and Passage handling. The UI defaults to full-passage windows. '
        'API callers default to original mode so recorded evaluation scripts remain reproducible. '
        'Use input_script="iast" and passage_mode="chunked" explicitly for new clients. '
        'Saved dashboard metrics still refer to their original benchmark configuration.', '',
        'Run `python scripts/evaluate_multilingual.py --build-only` to rebuild indexes without overwriting exported findings. '
        'Use `--output research/multilingual-rerun` for a separate evaluation, then inspect the new results. '
        'Run `python scripts/finalize_multilingual.py` to verify the original exported evaluation and audit indexes. '
        'Both trained model directories must already exist; no new model or dataset download is needed.', '',
        '## Remaining boundaries', '',
        'Explicit script selection avoids unsafe automatic language guessing. Mixed English/IAST phrases are not automatically segmented. '
        'IAST conventions beyond tested Unicode forms are not universally guaranteed. '
        'Max-window scoring can favor longer passages or match only one part of a multi-topic question. '
        'The known truncation and script-mismatch paths are addressed, but these tests do not establish expert-level Sanskrit understanding.', '']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()

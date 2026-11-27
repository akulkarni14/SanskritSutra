"""Explicit script conversion and source-preserving token windows."""
import hashlib
import unicodedata
import numpy as np
from indic_transliteration import sanscript
from .embedding_assignment import clean

VERSION = 'explicit-iast-token-windows-v1'


def normalize_query(text, input_script='auto'):
    value = clean(text)
    if input_script not in ('auto', 'iast'):
        raise ValueError('Supported input modes: auto, iast')
    if input_script == 'iast':
        if any('\u0900' <= c <= '\u097f' for c in value):
            raise ValueError('IAST mode expects Roman Sanskrit, not mixed Devanagari input')
        value = sanscript.transliterate(value.lower().replace('ṁ', 'ṃ'), sanscript.IAST, sanscript.DEVANAGARI)
    return clean(value)


def token_windows(text, tokenizer, max_length=128, overlap=24):
    """Windows reference character offsets in unmodified source text.

    Re-tokenize each substring to enforce the encoder limit, including special
    tokens. Offset boundaries may overlap at combining characters; source text
    is never decoded from token IDs or overwritten.
    """
    budget=max_length-tokenizer.num_special_tokens_to_add(pair=False)
    if budget <= overlap or overlap < 0:
        raise ValueError('Overlap must be smaller than the usable token budget')
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
    offsets=encoded['offset_mapping']
    if not offsets:
        return []
    windows=[];start=0
    while start<len(offsets):
        end=min(start+budget,len(offsets))
        begin_char=offsets[start][0]
        while begin_char>0 and unicodedata.combining(text[begin_char]):begin_char-=1
        while end>start:
            end_char=offsets[end-1][1]
            while end_char<len(text) and unicodedata.combining(text[end_char]):end_char+=1
            fragment=text[begin_char:end_char]
            size=len(tokenizer(fragment,add_special_tokens=True,truncation=False)['input_ids'])
            if size<=max_length:break
            end-=1
        if end<=start:
            raise ValueError('Cannot fit a source token into the configured window')
        windows.append({'start':begin_char,'end':end_char,'text':fragment,'tokens':size})
        if end==len(offsets):break
        start=max(start+1,end-overlap)
    return windows


def passage_ranking(query_vectors, chunk_vectors, chunks, limit=10):
    """Maximum cosine over query/document windows; each passage appears once."""
    scores=np.max(np.asarray(query_vectors,dtype='float32') @ chunk_vectors.T,axis=0)
    best={}
    for i,score in enumerate(scores):
        pid=chunks[i]['passage_id']
        if pid not in best or float(score)>best[pid]['score']:
            best[pid]={'passage_id':pid,'score':float(score),'chunk':chunks[i]}
    return sorted(best.values(),key=lambda r:(-r['score'],r['passage_id']))[:limit]


def fingerprint(directory):
    digest=hashlib.sha256()
    files=[directory/'documents.json',directory/'documents.npy']
    files+=sorted(p for p in (directory/'model').rglob('*') if p.is_file())
    for path in files:
        digest.update(str(path.relative_to(directory)).encode())
        with path.open('rb') as stream:
            for part in iter(lambda:stream.read(1024*1024),b''):digest.update(part)
    return digest.hexdigest()

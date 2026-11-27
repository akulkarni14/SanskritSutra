import unicodedata
import numpy as np
import pytest
from app.multilingual import normalize_query,token_windows,passage_ranking
from app.schemas import AssignmentSearchRequest


def test_explicit_iast_unicode_and_english_preservation():
    assert normalize_query('yogaḥ','iast')=='योगः'
    assert normalize_query(unicodedata.normalize('NFD','śāntiḥ'),'iast')=='शान्तिः'
    assert normalize_query('saṁskṛtam','iast')==normalize_query('saṃskṛtam','iast')
    assert normalize_query('What is karma?')=='What is karma?'
    assert normalize_query('karma','iast')=='कर्म'
    assert normalize_query('योगः')=='योगः'
    with pytest.raises(ValueError):normalize_query('योगः yogaḥ','iast')


def test_script_request_validation():
    with pytest.raises(ValueError):AssignmentSearchRequest(query='योग',input_script='iast')
    with pytest.raises(ValueError):AssignmentSearchRequest(query='yoga',passage_mode='invented')


class CharacterTokenizer:
    def num_special_tokens_to_add(self,pair=False):return 2
    def __call__(self,text,add_special_tokens=False,**kwargs):
        return {'input_ids':list(range(len(text)+(2 if add_special_tokens else 0))),
                'offset_mapping':[(i,i+1) for i in range(len(text))]}


def test_windows_cover_tail_fit_budget_and_keep_source():
    source='abcdefghij'*10
    windows=token_windows(source,CharacterTokenizer(),max_length=16,overlap=3)
    assert windows[0]['start']==0 and windows[-1]['end']==len(source)
    assert all(w['tokens']<=16 and w['text']==source[w['start']:w['end']] for w in windows)
    assert all(a['end']>=b['start'] for a,b in zip(windows,windows[1:]))
    with pytest.raises(ValueError):token_windows(source,CharacterTokenizer(),16,14)


def test_passage_aggregation_deduplicates_and_retains_best_excerpt():
    chunks=[{'passage_id':'a','start':0},{'passage_id':'a','start':5},{'passage_id':'b','start':0}]
    ranked=passage_ranking(np.array([[0,1]],dtype='float32'),np.array([[1,0],[0,1],[.5,.5]],dtype='float32'),chunks)
    assert [r['passage_id'] for r in ranked]==['a','b']
    assert ranked[0]['chunk']['start']==5

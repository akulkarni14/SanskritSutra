import json
import pytest
from app.semantic_search import fuse, validate_questions, TranslationIndex
from app.schemas import AssignmentSearchRequest


def test_weighted_rrf_unique_stable():
    assert fuse([['a','a','b'],['b','c']], [1,1]) == ['b','a','c']
    assert fuse([['a'],['b']], [0,1],limit=1) == ['b']
    with pytest.raises(ValueError):fuse([['a']],[-1])
    with pytest.raises(ValueError):fuse([['a']],[])


def test_judgments_reject_unknown_and_fake_grades():
    dataset={'questions':[{'id':'q','query':'Why give?','split':'test'}]}
    validate_questions(dataset,{'q':{'p':2}},{'p'})
    for labels in ({'q':{'missing':1}},{'q':{'p':True}},{'unknown':{'p':1}}):
        with pytest.raises(ValueError):validate_questions(dataset,labels,{'p'})
    dataset['questions'][0]['split']='unsupported'
    with pytest.raises(ValueError):validate_questions(dataset,{'q':{'p':1}},{'p'})


def test_translation_mode_english_only():
    assert AssignmentSearchRequest(query='Why forgive?',passage_mode='bilingual').passage_mode=='bilingual'
    with pytest.raises(ValueError):AssignmentSearchRequest(query='dharma',input_script='iast',passage_mode='bilingual')
    with pytest.raises(ValueError):AssignmentSearchRequest(query='धर्म',passage_mode='bilingual')


def test_missing_translation_index_is_explicit(tmp_path):
    from app.errors import RetrievalUnavailable
    with pytest.raises(RetrievalUnavailable,match='missing'):
        TranslationIndex(tmp_path,None,[])


def test_question_dataset_has_frozen_disjoint_splits():
    from app.config import ROOT
    data=json.loads((ROOT/'data/semantic/questions.json').read_text(encoding='utf-8'))
    validate_questions(data,{},set())
    assert {s:sum(q['split']==s for q in data['questions']) for s in ('dev','test','unsupported')}=={'dev':6,'test':12,'unsupported':2}
    assert len({q['query'] for q in data['questions']})==20


def test_semantic_summary_matches_saved_experiment():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.config import ROOT
    saved=json.loads((ROOT/'research/semantic/results.json').read_text(encoding='utf-8'))
    response=TestClient(app).get('/api/option2/semantic')
    assert response.status_code==200
    result=response.json()
    assert result['test']==saved['test'] and result['selection']==saved['selection']
    assert result['split_counts']=={'dev':6,'test':12,'unsupported':2}

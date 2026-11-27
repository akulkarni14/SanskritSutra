import hashlib
import importlib.util
import json
from pathlib import Path
import pytest
from app.config import ROOT, setting

spec=importlib.util.spec_from_file_location('notebook_support',ROOT/'scripts/notebook_support.py')
support=importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)

def project(path):
    (path/'backend').mkdir(parents=True)
    (path/'scripts').mkdir()
    (path/'backend/pyproject.toml').write_text('')
    (path/'scripts/option2.py').write_text('')
    return path

def test_root_discovery_is_folder_independent(tmp_path):
    root=project(tmp_path/'uploaded crosslingual')
    assert support.find_project_root(cwd=tmp_path,content=tmp_path)==root.resolve()
    notebooks=root/'notebooks';notebooks.mkdir()
    assert support.find_project_root(cwd=notebooks,content=tmp_path)==root.resolve()
    project(tmp_path/'other')
    with pytest.raises(ValueError,match='Multiple'):support.find_project_root(cwd=tmp_path,content=tmp_path)
    assert support.find_project_root(str(root),cwd=tmp_path)==root.resolve()

def test_missing_project_and_checkpoint_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError,match='Extract'):support.find_project_root(cwd=tmp_path,content=tmp_path)
    assert support.checkpoint_ready(tmp_path/'absent') is False
    partial=tmp_path/'partial';partial.mkdir()
    (partial/'results.json').write_text('{}')
    with pytest.raises(RuntimeError,match='Incomplete'):support.checkpoint_ready(partial)
    assert (partial/'results.json').exists()

def test_complete_checkpoint_requires_weights(tmp_path):
    for name in ['results.json','documents.json','documents.npy','model/modules.json']:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);p.write_text('{}')
    with pytest.raises(RuntimeError,match='weights'):support.checkpoint_ready(tmp_path)
    (tmp_path/'model/model.safetensors').write_bytes(b'test fixture')
    assert support.checkpoint_ready(tmp_path)

def test_checkpoint_specific_runtime_avoids_bundled_stale_results(tmp_path):
    data=tmp_path/'data/semantic';data.mkdir(parents=True)
    (data/'questions.json').write_text('{}');(data/'judgments.json').write_text('{}')
    original=tmp_path/'research/semantic-runtime';original.mkdir(parents=True)
    (original/'pool.json').write_text(json.dumps({'fingerprint':'old','question_sha256':'old'}))
    selected=support.semantic_runtime_path(tmp_path,'new')
    assert selected!=original and selected.name.startswith('semantic-runtime-')
    assert json.loads((original/'pool.json').read_text())['fingerprint']=='old'
    selected.mkdir()
    (selected/'pool.json').write_text(json.dumps({'fingerprint':'new','question_sha256':hashlib.sha256(b'{}').hexdigest()}))
    assert support.semantic_runtime_path(tmp_path,'new')==selected

def test_assignment_configuration(monkeypatch):
    monkeypatch.delenv('CROSSLINGUAL_LLM_MODEL',raising=False)
    assert setting('LLM_MODEL','fallback')=='fallback'
    monkeypatch.setenv('CROSSLINGUAL_LLM_MODEL','current-local')
    assert setting('LLM_MODEL')=='current-local'

def test_setup_source_is_valid_python():
    source=support.setup_cell()
    compile(source,'notebook_setup','exec')
    assert 'sys.path.insert' in source and 'PYTHONPATH' in source
    assert 'PROJECT_ROOT' in source

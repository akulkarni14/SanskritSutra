"""Standard-library notebook startup and safe artifact reuse checks."""
import hashlib
import json
import os
from pathlib import Path


def find_project_root(explicit='', cwd=None, content='/content'):
    from pathlib import Path
    def valid(path):
        return (path/'backend/pyproject.toml').is_file() and (path/'scripts/option2.py').is_file()
    if explicit:
        path=Path(explicit).expanduser().resolve()
        if not valid(path):
            raise FileNotFoundError('PROJECT_ROOT must point to the extracted Crosslingual repository, not the notebook or ZIP file.')
        return path
    current=Path(cwd or Path.cwd()).resolve()
    # Do not accidentally select an outer workspace when testing/extracting a
    # different project beneath it. Only the conventional notebook/script parent.
    roots=(current,current.parent) if current.name in ('notebooks','scripts') else (current,)
    for path in roots:
        if valid(path):return path
    matches=set()
    for base in (current, Path(content)):
        if not base.is_dir():continue
        if valid(base):matches.add(base.resolve())
        for path in base.iterdir():
            if path.is_dir() and valid(path):matches.add(path.resolve())
    if len(matches)==1:return matches.pop()
    if len(matches)>1:
        raise ValueError('Multiple extracted projects found. Set PROJECT_ROOT explicitly.')
    raise FileNotFoundError('Extract Anany_Kulkarni_AI_ML_Assignment_Option2.zip first (for example into /content/crosslingual), then set PROJECT_ROOT to the folder containing backend and scripts. A notebook alone does not contain the project.')


def checkpoint_ready(directory):
    directory=Path(directory)
    if not directory.exists():return False
    required=['results.json','documents.json','documents.npy','model/modules.json']
    if not all((directory/f).is_file() for f in required):
        raise RuntimeError(f'Incomplete checkpoint: {directory.name}. Restore its complete model/data files or move this partial run to a separately named backup before retrying. Nothing was deleted.')
    weights=list((directory/'model').rglob('*.safetensors'))+list((directory/'model').rglob('pytorch_model.bin'))
    if not weights:raise RuntimeError(f'Checkpoint {directory.name} has no model weights; restore them before reuse.')
    return True


def semantic_runtime_path(root, checkpoint_hash):
    """Reuse compatible complete results; version incompatible bundled artifacts."""
    root=Path(root)
    inputs=b''.join((root/'data/semantic'/name).read_bytes() for name in ('questions.json','judgments.json'))
    version=hashlib.sha256(checkpoint_hash.encode()+inputs).hexdigest()[:16]
    candidates=[root/'research/semantic-runtime',root/f'research/semantic-runtime-{version}']
    for path in candidates:
        if not path.exists():return path
        pool=path/'pool.json'
        if pool.exists():
            frozen=json.loads(pool.read_text(encoding='utf-8'))
            if frozen.get('fingerprint')==checkpoint_hash and frozen.get('question_sha256')==hashlib.sha256((root/'data/semantic/questions.json').read_bytes()).hexdigest():
                result=path/'results.json'
                if not result.exists():return path
                selection=json.loads(result.read_text(encoding='utf-8'))['selection']
                if selection.get('judgment_sha256')==hashlib.sha256((root/'data/semantic/judgments.json').read_bytes()).hexdigest():return path
    raise RuntimeError('A versioned runtime folder is incompatible or incomplete. Preserve it and choose another output directory explicitly.')


def execution_environment(root):
    """Keep Jupyter runtime files inside the workspace; do not suppress warnings."""
    root=Path(root)
    for key,folder in [('IPYTHONDIR','ipython'),('JUPYTER_RUNTIME_DIR','jupyter-runtime')]:
        path=root/'.cache'/folder
        path.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault(key,str(path))


def setup_cell():
    import inspect
    return '''from pathlib import Path
import sys, subprocess, os, json, importlib.util, importlib.metadata
# Optional override: the folder containing backend/ and scripts/, not the ZIP itself.
PROJECT_ROOT = ""
''' + inspect.getsource(find_project_root) + '''
ROOT = find_project_root(PROJECT_ROOT)
os.chdir(ROOT)
# A fresh pip editable install is not guaranteed to update this live kernel's import path.
for folder in (ROOT/'backend', ROOT/'scripts'):
    if str(folder) not in sys.path: sys.path.insert(0, str(folder))
os.environ['PYTHONPATH'] = str(ROOT/'backend') + os.pathsep + os.environ.get('PYTHONPATH', '')
def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
required = ['sentence_transformers','faiss','torch','numpy','fastapi','pydantic',
            'uvicorn','dotenv','rank_bm25','indic_transliteration','httpx','pytest']
missing = [name for name in required if importlib.util.find_spec(name) is None]
old_pydantic = 'pydantic' not in missing and int(importlib.metadata.version('pydantic').split('.')[0]) < 2
if missing or old_pydantic:
    run('-m','pip','install','-e','./backend[dense,test]')
    importlib.invalidate_caches()
from notebook_support import checkpoint_ready, semantic_runtime_path
import app, torch
assert Path(app.__file__).resolve().is_relative_to(ROOT/'backend'), 'Another app package shadows this project; restart the kernel after correcting PROJECT_ROOT.'
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Crosslingual runtime:', sys.version.split()[0], 'training device:', device)
if device != 'cuda':
    print('GPU not detected. In Colab, choose Runtime > Change runtime type > T4 GPU, then restart and rerun from the first cell.')
print('Retrieval verification uses CPU.')
'''


def save_executed(notebook, path, root):
    """Redact only the absolute workspace prefix; retain warnings and results."""
    import copy
    import nbformat
    clean=copy.deepcopy(notebook)
    def redact(value):
        if isinstance(value,str):
            return value.replace(str(root),'<project>').replace(Path(root).as_posix(),'<project>')
        if isinstance(value,list):return [redact(v) for v in value]
        if isinstance(value,dict):return {k:redact(v) for k,v in value.items()}
        return value
    for cell in clean.cells:
        if cell.cell_type=='code':cell.outputs=[nbformat.from_dict(redact(o)) for o in cell.outputs]
    clean.metadata['output_path_redaction']='Absolute local workspace prefix replaced with <project>; results and warnings retained.'
    nbformat.validate(clean)
    nbformat.write(clean,path)

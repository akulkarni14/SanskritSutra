"""Check ZIP integrity and run packaged backend tests using installed dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = ROOT/'.cache'
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='submission-smoke-', dir=cache) as temp:
        destination = Path(temp).resolve()
        with ZipFile(ROOT/'dist/Anany_Kulkarni_AI_ML_Assignment_Option2.zip') as archive:
            for name in archive.namelist():
                assert (destination/name).resolve().is_relative_to(destination)
            archive.extractall(destination)
        manifest = json.loads((destination/'SUBMISSION-MANIFEST.json').read_text())
        for name, expected in manifest.items():
            assert hashlib.sha256((destination/name).read_bytes()).hexdigest() == expected
        env = dict(os.environ, PYTHONPATH=str(destination/'backend'), CROSSLINGUAL_GENERATION_ENABLED='false')
        notebook=json.loads((destination/'notebooks/option2_encoder_colab.ipynb').read_text(encoding='utf-8'))
        setup=next(c for c in notebook['cells'] if c['cell_type']=='code')
        source=''.join(setup['source']) if isinstance(setup['source'],list) else setup['source']
        subprocess.run([sys.executable,'-c',source],cwd=destination/'notebooks',env=env,check=True)
        subprocess.run([sys.executable, '-m', 'pytest', 'backend/tests', '-q',
                        '--basetemp', str(destination/'test-temp')], cwd=destination, env=env, check=True)
        subprocess.run([sys.executable, '-c',
            "from app.config import ROOT; from app.main import create_app; from fastapi.testclient import TestClient; "
            "print('Packaged source:',ROOT); "
            "exec(\"with TestClient(create_app()) as c:\\n assert c.get('/api/health').status_code == 200\\n assert c.get('/api/option2/summary').json()['status'] == 'not_trained'\")"],
            cwd=destination, env=env, check=True)
    print('ZIP checksums, extracted notebook bootstrap, extracted-source tests and no-checkpoint startup passed. Existing dependency environment reused; not a fresh dependency installation.')


if __name__ == '__main__':
    main()

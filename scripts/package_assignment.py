"""Build an allowlisted source submission; never bundle private .env or weights."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ['README.md', 'LICENSE', '.env.example', '.gitignore',
    'backend/app/**/*.py', 'backend/tests/**/*.py', 'backend/pyproject.toml', 'backend/requirements-lock.txt',
    'apps/web/src/**/*', 'apps/web/tests/**/*', 'apps/web/e2e/**/*', 'apps/web/public/**/*',
    'apps/web/*.json', 'apps/web/*.ts', 'apps/web/index.html',
    'scripts/*.py', 'docs/*.md', 'notebooks/*.ipynb',
    'data/manifests/itihasa.json',
    'data/option2/*.json*', 'data/option2-encoder/*.json*', 'data/option2-study/*.json*', 'data/semantic/*.json',
    'research/option2/*', 'research/option2-encoder/*', 'research/option2-study/*', 'research/multilingual/*', 'research/semantic/*', 'research/semantic-runtime*/*']


def main():
    required = ['research/option2-encoder/report.md', 'research/option2-encoder/verification.json',
                'notebooks/option2_encoder_local_executed.ipynb', 'research/option2/LICENSE-2.0.txt']
    for name in required:
        assert (ROOT/name).is_file(), f'Missing deliverable: {name}'
    files = sorted({p for pattern in PATTERNS for p in ROOT.glob(pattern) if p.is_file()
                    and '__pycache__' not in p.parts})
    dist = ROOT/'dist'
    dist.mkdir(exist_ok=True)
    output = dist/'Anany_Kulkarni_AI_ML_Assignment_Option2.zip'
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, p.relative_to(ROOT).as_posix())
        archive.writestr('SUBMISSION-MANIFEST.json', json.dumps(manifest, indent=2))
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert '.env' not in names
        assert not any(n.startswith('archive/') for n in names)
        assert not any(n.startswith(('storage/', '.venv/', 'apps/web/node_modules/')) for n in names)
    print(json.dumps({'archive':str(output), 'files':len(files), 'bytes':output.stat().st_size,
                      'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()

# SanskritSutra

SanskritSutra is a local-first research workspace for exploring Sanskrit texts with retrieval, source inspection, learning activities, and temporary document analysis.

The primary collection is the aligned Itihasa Sanskrit–English corpus and its trained multilingual retrieval checkpoint. A smaller DCS Yoga Sūtra collection supports provenance-rich lookup, daily reading, and the source-identification challenge.

## Features

- Itihasa-first search with English, Sanskrit, IAST, and Devanagari input.
- BM25, dense, and hybrid retrieval modes.
- Source identifiers, dataset line references, licences, and attribution.
- Optional local Ollama/Mistral evidence explanation.
- Daily source-linked passage and validated source-identification challenge.
- Pasted text and text-based PDF extraction, review, matching, and deletion.
- Research Lab metrics and saved experiment artifacts.
- Responsive light and dark interface.

Similarity scores are ranking signals, not confidence. Generated text is tentative interpretation, not scholarly consensus. Scanned-document OCR is not presented as verified Sanskrit.

## Project layout

```text
apps/web/       React + TypeScript + Vite frontend
backend/app/    FastAPI API, retrieval, generation, documents
data/           Itihasa data and semantic resources
data/sanskrit/  DCS corpus, manifests, licence and Learn data
storage/        Local checkpoints, vectors and SQLite data (ignored by Git)
research/       Reports, evaluations and sample outputs
scripts/        Training, indexing and evaluation utilities
notebooks/      Reproducible model-training notebooks
docs/           Architecture, provenance, security and methodology
archive/        Earlier project and assignment material
```

## Run locally on Windows

From the repository root, start the backend:

```powershell
cd "C:\Users\Somanth\PROJECTS\sanskrit sutra"
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --app-dir backend
```

In a second terminal, start the frontend:

```powershell
cd "C:\Users\Somanth\PROJECTS\sanskrit sutra\apps\web"
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. API documentation is at `http://127.0.0.1:8000/docs`.

If the virtual environment is missing, create it with `python -m venv .venv` and install the backend package from `backend/pyproject.toml`. Use `npm.cmd` if PowerShell blocks `npm.ps1`.

## Ollama explanations

Retrieval works without an LLM. To enable the explanation control in the Research evidence panel:

```powershell
ollama serve
ollama list
```

Configure `.env`:

```env
CROSSLINGUAL_GENERATION_ENABLED=true
CROSSLINGUAL_LLM_PROVIDER=ollama
CROSSLINGUAL_LLM_MODEL=mistral:latest
CROSSLINGUAL_OLLAMA_URL=http://127.0.0.1:11434
```

Restart the backend after changing `.env`. The local provider receives the query and a small set of retrieved passages. Citation identifiers are checked against those passages.

## Collections

### Itihasa (primary)

The default collection uses the trained local multilingual encoder and artifacts under `storage/option2-encoder-v2`. It searches aligned Sanskrit–English records and retains source split and line identifiers. The `/api/option2/*` routes remain available for the notebooks and saved experiment tooling.

### DCS Yoga Sūtra (companion)

`data/sanskrit/` contains 186 records from four pinned DCS CoNLL-U files. The manifests record source revision, hashes, processing notes, attribution, and CC BY 4.0 licensing. Generated Devanagari is separate from source IAST; a print edition is not asserted.

## API routes

```text
GET  /api/health
POST /api/research/search
POST /api/research/answer
GET  /api/corpus/texts
GET  /api/corpus/passages/{passage_id}
GET  /api/learn/daily-passage
GET  /api/learn/challenges
POST /api/learn/challenges/{challenge_id}/attempt
POST /api/documents/extract
POST /api/documents/analyze
DELETE /api/documents/{document_id}
GET  /api/option2/summary
```

## Tests and evaluation

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q

cd ..\apps\web
npm.cmd run build
npm.cmd test
```

Training notebooks are in `notebooks/`. Evaluation and reports are in `research/`; reusable scripts are in `scripts/`.

## Privacy and data handling

- Canonical source records are immutable; derived search representations are separate.
- Uploaded documents are temporary local records and can be deleted.
- Uploaded text is never silently added to the canonical corpus.
- There are no accounts, public profiles, points, leaderboards, or tracking services.
- Do not commit `.env`, private documents, model weights, or local `storage/` artifacts.

See [docs/data_provenance.md](docs/data_provenance.md), [docs/security.md](docs/security.md), [docs/methodology.md](docs/methodology.md), and [docs/limitations.md](docs/limitations.md).

## Licensing

Application code follows the repository `LICENSE`. Corpus-specific licences and attribution are recorded under `data/sanskrit/manifests/` and in the upstream dataset cards. Verify each source manifest before redistributing data.

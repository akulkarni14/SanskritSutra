# SanskritSutra

## AI/ML assignment — Option 2

Implemented: pinned GitHub Itihāsa download, English–Sanskrit aligned pairs,
deduplicated train/dev/test subsets, contrastive projection training over a frozen
multilingual encoder, saved SentenceTransformer checkpoint, before/after retrieval
evaluation, and a trained-model demo in Research Lab.
See [setup, methodology, licensing and limitations](docs/option2.md),
[Colab notebook](notebooks/option2_colab.ipynb), and [measured report](research/option2/report.md).
The original DCS research features described below remain available separately.

Local model integration is available through Ollama; see
[local model setup and limitations](docs/local-model.md). This machine is configured
for its existing `mistral:latest` model. Research Lab's **Explain retrieved evidence**
action generates tentative, citation-checked interpretations after retrieval.

**A source-grounded Sanskrit research workspace.** Local-first retrieval, visible
provenance, reproducible experiments, and an interface built for close reading.

Research prototype, not a finished scholarly system. It includes a real licensed
corpus and working search without an API key. Human benchmark annotation, parallel
translations, and independent textual review remain release gates.

## What you can do

- Search 186 DCS Yoga Sūtra records with IAST, Devanagari, or English input.
- Compare BM25, CPU sentence embeddings + FAISS, and reciprocal rank fusion.
- Inspect original IAST, generated Devanagari, source URLs, licence, identifiers,
  hashes, and processing notes; compare up to three passages side by side.
- Run diagnostic evaluation, inspect missed judgments, and export JSON/CSV.
- Read a deterministic daily passage, complete a source-reference challenge, and
  save/reset local reading progress without points or accounts.
- Paste text or extract a text-based PDF, review/correct an excerpt, search for
  candidate sources, reopen stored documents, and delete temporary data.
- Optionally connect a hosted model for tentative evidence-linked interpretation.
  Generation is off by default; it is not needed for retrieval.

English semantic retrieval is experimental: this initial corpus has **no English
translations**. Retrieved candidates and similarity scores are not verified answers.

## Architecture and stack

React 19 / TypeScript / Vite / Tailwind → FastAPI / Pydantic → independent
retrieval, generation, learning, document, and evaluation modules. SQLite stores
local progress and temporary extracted text. JSONL and versioned manifests hold
the canonical corpus. Local FAISS indexes and model caches are generated files.

See [architecture and diagram](docs/architecture.md), [data provenance](docs/data_provenance.md),
[methodology](docs/methodology.md), [security](docs/security.md), and
[limitations](docs/limitations.md).

## Setup — Windows PowerShell

Prerequisites: Python 3.10+ and Node 22+ (tested with Python 3.10.11, Node 24.14.1).
Use `npm.cmd` where PowerShell execution policy blocks `npm.ps1`.
From the repository root:

```powershell
# On this machine, the Windows python alias is broken. Use the installed runtime:
& 'C:\Users\Somanth\AppData\Local\Programs\Python\Python310\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ./backend
```

On another machine, use your actual Python interpreter (for example
`py -3.10 -m venv .venv`). For a smaller **BM25-only** environment, replace the two
install commands with `python -m pip install -e './backend[test]'` using the
virtual environment's interpreter. Dense dependencies are optional; missing
models/indexes return a useful 503 rather than pretending to run dense search.
The full lock file records the tested Windows/Python environment; other platforms
may need to resolve `./backend[test,dense]` instead.

The bundled corpus is already ingested and needs no download:

```powershell
.\.venv\Scripts\python.exe scripts\validate_corpus.py
```

Only if creating a fresh corpus checkout without `data/corpus.jsonl`, run
`scripts/ingest_corpus.py`. It fetches exactly four pinned source files plus the
licence declaration and refuses to overwrite existing canonical data. Do not
delete the distributed corpus merely to rerun ingestion.

Build the dense index (first run needs internet for model weights):

```powershell
.\.venv\Scripts\python.exe scripts\build_index.py --download
```

Subsequent rebuilds can omit `--download`. The model is pinned to
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` at revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, Apache-2.0 per its model card.
It uses CPU, 384-dimensional normalized vectors and cosine similarity.
Model weights are not bundled or committed. No Hugging Face token is required.

Start the backend in terminal 1:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in terminal 2:

```powershell
cd apps\web
npm.cmd ci
npm.cmd run dev
```

Open **http://127.0.0.1:5173**. API docs: **http://127.0.0.1:8000/docs**.
Keep both servers bound to loopback. No Docker, Redis, PostgreSQL, or cloud setup
is needed. The agent's Windows sandbox may block Vite/esbuild reading parent
directories; running the documented commands in an ordinary local terminal avoids
that agent-specific restriction.

## Configuration

No environment variables are required for search. `.env.example` documents all
options. Create a private `.env` only when changing defaults.

| Variable | Purpose |
|---|---|
| `SUTRA_STORAGE` | Local SQLite/model/index directory; default `storage` |
| `SUTRA_MODEL` | Sentence-transformer model identifier |
| `SUTRA_MODEL_REVISION` | Pinned model commit; rebuild index when changed |
| `SUTRA_GENERATION_ENABLED` | `false` by default; explicit opt-in |
| `SUTRA_LLM_URL` | Chat-completions-compatible provider endpoint |
| `SUTRA_LLM_MODEL` | Provider model name; no default paid model |
| `SUTRA_LLM_KEY` | Backend-only provider secret |

Optional interpretation sends the query and retrieved corpus evidence to your
provider, which may charge and retain data. Configure all three provider values
before enabling it. Hosted generation was **not live-tested**; automated tests use
local fake providers to validate abstention and citation handling. No OpenAI SDK
or paid provider is required. Document matching remains local and retrieval-only.

## Reproducible evaluation

```powershell
.\.venv\Scripts\python.exe scripts\run_evaluation.py --method bm25
.\.venv\Scripts\python.exe scripts\run_evaluation.py --method dense
.\.venv\Scripts\python.exe scripts\run_evaluation.py --method hybrid
.\.venv\Scripts\python.exe scripts\export_report.py
```

Fixed `candidate-v1` has 34 agent-created questions, 32 with draft positive qrels,
two unsupported/excluded questions, and **zero human-reviewed questions**.
This is a diagnostic development set, not a validated held-out benchmark.
`prepare_candidates.py` documents its construction and refuses to overwrite it.
The requested human-reviewed benchmark target is not met.

Actual run artifacts live in `research/results/`. The generated
[research report](research/reports/retrieval-study.md) contains metrics, category
breakdowns, missed judgments, exact run IDs, and limitations.
[CSV results](research/reports/metrics.csv) contain the same measured aggregates.
Results do not measure generation faithfulness or establish statistical significance.

## Testing and build

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q --basetemp .cache/pytest-local
.\.venv\Scripts\python.exe -m pip check
cd apps\web
npm.cmd test
npm.cmd run build
npx.cmd playwright install chromium
npm.cmd run test:e2e
```

The pytest temporary directory is reserved for tests and may be cleared by pytest;
never point it at a directory containing work. Browser tests start the backend and
frontend if not already running, use `storage/e2e`, and may add test progress there.
Backend unit/API tests use isolated SQLite fixtures; no paid API calls or model
downloads are required. FAISS mechanics use a small deterministic vector fixture.
Real embedding behavior is exercised by separately recorded experiments.

`npm run build` includes TypeScript checks. Production static assets are in
`apps/web/dist`; serving them with an API reverse proxy is a future deployment step.
Vite preview is not configured as a production API host.

## API examples

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/research/search -Method Post -ContentType 'application/json' -Body '{"query":"citta","method":"bm25","limit":5}'
Invoke-RestMethod http://127.0.0.1:8000/api/corpus/passages/dcs-50186
```

See [API contract](docs/api.md) and the generated OpenAPI docs for all request
schemas. Search limits: 4,000 characters, 30 results maximum. Text filters operate
before ranking/fusion. Source records are fetched individually; no full-corpus API.

## Release status and next milestone

Read [engineering handoff](docs/handoff.md) for actual test outcomes and release
gates, and [demo walkthrough](docs/demo.md) for an interview demonstration.
The next milestone is human review of candidate qrels, a reusable attributed
parallel translation, and a frozen held-out evaluation split. OCR, more games,
public hosting, and complex model comparisons are deliberately deferred.

Code: MIT. DCS data: CC BY 4.0 with Oliver Hellwig attribution. Retain the source
manifests and data attribution on redistribution. This directory was initially
not a Git repository; no commit, remote push, or public release is implied.

# Engineering handoff — 2026-11-04

## Outcome and architecture
A runnable local research prototype was built from an otherwise empty workspace.
The original `prompt reference.txt` is preserved. Installed Python 3.10.11 was
used; no new Python runtime was required. No Git commit, push, public deployment,
or paid model request was made.

React/TypeScript/Vite/Tailwind → FastAPI/Pydantic → independent corpus, retrieval,
generation, learning, document and evaluation services. Canonical JSONL and hashed
manifests are separate from local FAISS/model caches and SQLite temporary data.

## Implemented modules
- `backend/app/`: schemas, validated corpus loader, normalization, BM25, CPU
  sentence-transformer/FAISS, RRF, metrics, API, optional generation/citation
  checks, isolated PDF extraction, SQLite and learning services.
- `apps/web/`: responsive research, source inspection, parallel reading, Lab,
  Learn, Documents, methodology, reusable cards/controls and typed API client.
- `data/`: 186 canonical source records, corpus/source/licence manifests and
  evidence, curated learning definitions, fixed diagnostic candidates.
- `scripts/`: bounded pinned-source ingestion, validation, index build,
  candidate construction, evaluation, report/CSV export and test PDF generation.
- `research/`: real JSON experiments, study/CSV, screenshots, human generation
  review schema. `docs/`: architecture, provenance, methodology, security,
  limitations, API, demo and handoff. Root README, environment template and licence.

## Completed behavior
API-key-free search with three methods; tested IAST/Devanagari support; text
filters and retrieval parameters; original/generated-script labels; full source
inspection and export; up to three-passage comparison; adjacent-record links;
local reading progress/reset; stable daily passage; source-validated challenge;
paste/PDF extraction and page review; corrected excerpt matching; document
reopening/deletion; actual experiment metrics, error analysis and JSON export.

Translation attribution and comparison are supported by schemas/renderers, but
the corpus has no translations. Optional generation implements a provider
protocol, evidence gating, validated IDs, abstention, failure fallback and an
unverified-interpretation label. Hosted calls and semantic faithfulness have
**not** been live-tested. Document matching is retrieval-only.

## Sources and retrieval configuration
Oliver Hellwig's Digital Corpus of Sanskrit: four Yoga Sūtra chapter files,
revision `8aeed5a1343d0e48b64eb32af8c00e8c6eb29359`, 186 exported records.
`dcs/data/readme.md` explicitly declares CC BY 4.0 for that directory and children.
This declaration was checked and fetched; attribution and evidence remain in
manifests. Original IAST/IDs are preserved; Devanagari is generated separately.
Source verification does not establish independent print-edition verification.

Dense: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, Apache-2.0 per model card. CPU,
384-dimensional normalized vectors, FAISS IndexFlatIP cosine search. BM25 k1=1.5,
b=0.75. Hybrid RRF k=60 with 50 candidates per component. Model/index files are
local and ignored by version control; actual model download and index build ran.

## Actual diagnostic results
34 agent-created candidate questions; 32 scored, two excluded without positive
qrels, **zero human reviewed**. Development diagnostics, not a validated held-out
benchmark. No significance or general Sanskrit-competence claim.

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.7813 | 0.7813 | 0.7656 | 0.7697 |
| Dense | 0.7656 | 0.7813 | 0.6180 | 0.6553 |
| Hybrid | 0.7969 | 0.8438 | 0.7636 | 0.7810 |

All three current runs completed without retrieval failures. The
[research report](../research/reports/retrieval-study.md) links raw runs and lists
category results and concrete misses. Direct lookups dominate the small set.

## Verification actually performed

| Check | Actual outcome |
|---|---|
| Python stdlib, SSL, SQLite, virtual environment | Installed Python 3.10.11 works |
| Corpus validation | 186 valid records; hash/source/licence checks passed |
| Backend unit/API/PDF/vector/metric tests | 37 passed |
| Fresh project-local environment from Python lockfile | Installed; same 37 tests passed |
| Python dependency consistency | No broken requirements |
| Clean frontend install from package-lock | `npm ci --offline` succeeded using cache |
| TypeScript + frontend production bundle | Passed |
| Frontend interaction tests | 6 passed |
| Chromium workflows | 6 passed, including PDF upload and deletion |
| Desktop/mobile screenshots | Inspected; muted contrast strengthened |
| npm vulnerability audit after Vitest update | 0 reported vulnerabilities |
| Paid provider / generation faithfulness | Not run |

Fixed initial failures: joined Devanagari lookup; pytest temporary-directory
permissions; vulnerable Vitest dependencies. Vite's Windows agent sandbox
restriction required running build/browser checks outside it. Retained compatible
Vite 6 and upgraded Vitest after a broader upgrade produced peer conflicts.
Unit vector fixtures test mechanics; actual embedding behavior is measured by
the separately recorded experiments. No benchmark result was fabricated.

## Install and start
From root (the working `.venv` already exists):

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ./backend
.\.venv\Scripts\python.exe scripts\validate_corpus.py
.\.venv\Scripts\python.exe scripts\build_index.py --download
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd apps\web
npm.cmd ci
npm.cmd run dev
```

UI: http://127.0.0.1:5173 . API docs: http://127.0.0.1:8000/docs .
No environment variables or external APIs are required for core search. Optional
generation requires `CROSSLINGUAL_GENERATION_ENABLED=true`, `CROSSLINGUAL_LLM_URL`,
`CROSSLINGUAL_LLM_MODEL`, `CROSSLINGUAL_LLM_KEY`. It can incur costs and send queries/evidence
externally. Optional overrides: `CROSSLINGUAL_STORAGE`, `CROSSLINGUAL_MODEL`,
`CROSSLINGUAL_MODEL_REVISION`. Details are in `.env.example` and README.

## Deferred or blocked
- Manually reviewed benchmark: requires qualified human annotation; requested
  “3050” scale is unresolved (3,050 versus possibly 30–50). Neither is claimed.
- Reusable attributed English translations and additional texts: not bundled.
- Independent edition collation, general sandhi splitting, morphology and
  Pāṇinian parsing: not implemented or claimed.
- Hosted generation live verification and human faithfulness review: not done.
- Document-generated explanations, OCR, manuscripts, audio, extra games,
  cloud deployment and fine-tuning: deferred.
- Public-service hardening, comprehensive accessibility audit and cross-machine
  portability: not established. This is not a production-ready public service.

## Before public release / recommended milestone
Independently review the source selection and candidate qrels, obtain an attributed
reusable parallel translation, freeze separate development/held-out splits and
rerun experiments. Review abstention and generation faithfulness if enabling it.
Retain source attribution, check setup on another machine, and create/review the
initial Git release before publishing. The next milestone is **human-reviewed
bilingual evaluation**. The README and demo walkthrough support an honest
portfolio demonstration of the implemented engineering now.

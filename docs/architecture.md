# SanskritSutra architecture

SanskritSutra is a local-first monorepo with a React/Vite client and a FastAPI service.

## Runtime flow

1. The browser sends a typed query to `/api/research/search`.
2. The API selects the Itihasa collection by default or the DCS Yoga Sūtra companion collection.
3. BM25, local dense retrieval, or documented hybrid ranking returns source-linked records.
4. The UI displays original text, attributed English where available, identifiers, and provenance.
5. Optional `/api/research/answer` receives only retrieved evidence and calls local Ollama when enabled.

`backend/app/option2_demo.py` retains Itihasa retrieval. `backend/app/research.py` owns the DCS companion corpus. `backend/app/generation.py` owns local generation. `backend/app/document_text.py` extracts selectable-text PDFs. `backend/app/local_store.py` stores temporary documents and local progress. The frontend never receives provider credentials.

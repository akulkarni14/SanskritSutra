# SanskritSutra API

Start with `uvicorn app.main:app --reload --app-dir backend`; interactive documentation is available at `/docs`.

- `POST /api/research/search` — `{query, limit, collection, method}` where collection is `itihasa` or `yogasutra`, and method is `bm25`, `dense`, or `hybrid`.
- `POST /api/research/answer` — retrieves first, then optionally asks configured Ollama for a cited tentative explanation.
- `GET /api/corpus/texts` and `GET /api/corpus/passages/{passage_id}` — source inspection.
- `GET /api/learn/daily-passage`, `GET /api/learn/challenges`, and challenge attempt endpoint.
- `POST /api/documents/extract`, `POST /api/documents/analyze`, and `DELETE /api/documents/{document_id}`.

Legacy `/api/option2/*` routes remain for notebooks and saved Itihasa experiments.

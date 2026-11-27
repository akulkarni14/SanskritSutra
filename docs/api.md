# Option 2 API

Base URL: http://127.0.0.1:8000. Interactive documentation: /docs.

| Method | Route | Purpose |
|---|---|---|
| GET | /api/health | Service version, checkpoint presence, generation setting |
| GET | /api/option2/summary | Encoder training configuration and measured evaluation |
| GET | /api/option2/study | Multi-seed projection study results |
| GET | /api/option2/semantic | Separate conceptual-query evaluation |
| POST | /api/option2/search | Search the encoder checkpoint |
| POST | /api/option2/study/search | Search the selected study checkpoint |
| POST | /api/option2/answer | Retrieve evidence, then optionally request an explanation |

Search and answer JSON: {"query":"duty despite personal loss","limit":10,"input_script":"auto","passage_mode":"bilingual"}.
Query length: 1–4,000 characters; limit: 1–30.
input_script: auto or iast. passage_mode: original, chunked, or bilingual.
Bilingual mode requires English. IAST is explicitly converted for Sanskrit window retrieval.
Scores are ranking signals, not calibrated confidence.

Validation errors return 422; unavailable checkpoints/indexes return 503.
Foreign-origin mutations return 403; oversized declared request bodies return 413.
Unexpected failures return a generic 500. Health checks do not guarantee model readiness.

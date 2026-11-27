# Implementation record

## Initial inspection
The workspace contained only `prompt reference.txt`; no Git repository, source,
dependencies or tests existed. Preserve that prompt. Windows, Node 24.14.1,
npm 11.11.0, and Python 3.10.11 are available. Use `npm.cmd` because PowerShell
blocks npm.ps1. Use the installed interpreter through `.venv`, since the system
`python` alias is broken. Python 3.12 download was abandoned in favor of 3.10.

## Milestones
1. Foundation: schemas, provenance, licensed small corpus, setup.
2. Retrieval: BM25, CPU sentence embeddings, FAISS, RRF, evaluation.
3. Services: citations, optional generation, API, local storage.
4. Interface: research, source inspection, comparison, lab, methodology.
5. Learn and documents: curated source identification, daily selection, PDF/text.
6. Verification: unit/API/frontend/E2E tests, actual experiment report, handoff.

## Explicit research gates
Human annotation cannot be manufactured. Candidate evaluation questions must
be labeled unreviewed; diagnostic runs must not be reported as a validated
benchmark. The prompt says “3050”; preserve that literal requested target as an
unresolved scale ambiguity (possibly 30–50). Neither target can be described as
manually reviewed without actual human review. No commercial translation data
will be bundled solely because a GitHub repository labels itself MIT.

## Completed phases — 2026-11-04
- Foundation: existing Python 3.10 reused; schemas, bounded DCS ingestion,
  CC BY 4.0 evidence, corpus/source/licence manifests and validation implemented.
- Retrieval: BM25, real CPU embeddings/FAISS, RRF and independent evaluation
  implemented; all three methods actually ran against fixed diagnostic candidates.
- Services: API startup verified; citation/abstention paths, SQLite progress,
  source-reference challenge and isolated PDF extraction tested.
- Frontend: research, source inspection, comparison, Lab, Learn, Documents and
  methodology implemented with responsive navigation and explicit error states.
- Quality: 37 backend tests passed again in a fresh locked environment; six
  frontend tests, six Chromium E2E tests, TypeScript and production build passed.
  Clean npm installation succeeded. Final npm audit reported zero vulnerabilities.
- Documentation: provenance, methodology, security, API, demo, actual results and
  handoff written. Human qrels, parallel translations, independent edition review,
  live generation evaluation and public-hosting readiness remain incomplete.

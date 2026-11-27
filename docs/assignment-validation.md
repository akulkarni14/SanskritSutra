# Option 2 validation record

## Executed after assignment-only isolation

- Backend pytest: 42 passed.
- Frontend Vitest: 14 passed.
- Playwright Chromium: 8 passed, including actual checkpoint search and mobile navigation.
- TypeScript/Vite production build: passed.
- Core notebook: eight code cells executed locally.
- Study notebook: ten code cells executed locally.
- Existing training was reused; saved metrics and API rankings were reverified.
- Notebook source/execution correspondence and Python compilation passed.

The smaller backend suite reflects its assignment-only scope, not skipped failing tests.

The API contract test requires exactly the health endpoint and six Option 2 endpoints.
It checks startup, query bounds, request size and browser-origin rejection.
Metric edge cases are tested separately from model outcomes.

Run backend tests, frontend tests, TypeScript/Vite build, browser tests and notebook validation using README commands.
The source ZIP smoke test checks checksums, extracted notebook setup, packaged backend tests and startup without weights.
It reuses installed dependencies; it does not prove fresh dependency installation.

Notebook execution reuses complete trained checkpoints and reruns evaluation verification.
Expert relevance review and generated-answer faithfulness evaluation are outside the recorded retrieval metrics.

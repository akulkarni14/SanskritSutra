# Five-minute demonstration

1. Start the two services using the README. The core has no API-key requirement.
2. On Research, click `citta`. Inspect a result: original IAST, generated
   Devanagari, source reference, licence, and processing notes. Explain the absence
   of a bundled translation rather than improvising one.
3. Search `योगश्चित्तवृत्तिनिरोधः` to demonstrate the explicit whole-passage alias.
   Explain that this is not general sandhi splitting.
4. Select two passages and open comparative reading. Mark a source record read.
5. Select dense or hybrid (after building the index). Show component ranks and
   explain why a similarity score is not a probability. An English paraphrase can
   expose a real limitation of this Sanskrit-only corpus.
6. Search `zxqnonexistenttoken` with BM25. Show the no-evidence state.
7. Open the Lab, inspect saved runs, run BM25, inspect missed judgments and export
   JSON. State clearly: 34 candidate questions, 32 scored, zero human-reviewed.
8. Open Learn, answer the source-reference question, and inspect its source.
   Completion stays local and carries no points or competition.
9. Paste `yogaś cittavṛttinirodhaḥ` into Documents, review, match, then delete.
   Text PDFs preserve page references; scanned PDFs are unsupported.
10. End with methodology and the next research milestone: human relevance review,
    attributed parallel translations and an untouched held-out test split.

Do not present the prototype as production-ready, the candidate qrels as expert
annotations, or optional generation as validated interpretation.

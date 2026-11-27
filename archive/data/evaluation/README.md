# Candidate-v1 — fixed diagnostic questions

34 agent-created questions; 32 draft positive judgments and two unsupported cases.
No human or expert review has occurred. Do not describe this as a validated
benchmark, untouched test set, or 30–50/3,050 manually reviewed questions.

The source and Devanagari lookup variants were derived mechanically from real
records, the lemma queries copy source annotations, and the eight English or
multi-passage questions were drafted by the coding assistant. English wording
and relevance judgments require qualified human review.

`review_status` remains `unreviewed`; `annotation_notes` records provenance.
The evaluator permits these rows only as clearly labeled diagnostic measurements.
Questions without positive judgments are excluded from relevance aggregates.
Missing passage references invalidate the run rather than shrinking denominators.

This dataset was used during development; no held-out claim is made. Before
model selection, create independently reviewed development and held-out splits,
record reviewers and adjudication, and increment the dataset version.

Sanskrit excerpts retain DCS CC BY 4.0 attribution to Oliver Hellwig.

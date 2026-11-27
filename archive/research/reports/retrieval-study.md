# SanskritSutra retrieval study — diagnostic report

## 1. Abstract
This local research prototype compares lexical, dense, and fused retrieval over
a small attributed Sanskrit corpus. The measurements below were computed from
actual runs. The relevance annotations are agent-created candidates, not human
reviewed. No general retrieval-quality or statistical significance claim follows.

## 2. Research question
How do BM25, multilingual sentence embeddings, and reciprocal rank fusion behave
on direct lookup, script variation, source lemmas, and English paraphrases in a
small Sanskrit-only collection?

## 3. Dataset and provenance
186 records from four DCS Yoga Sūtra CoNLL-U chapter files, revision
`8aeed5a1343d0e48b64eb32af8c00e8c6eb29359`. Attribution: Oliver Hellwig, DCS.
Upstream explicitly declares CC BY 4.0 for dcs/data and child directories.
Original IAST is verbatim. Devanagari is generated; lemma annotations are copied
separately. No English translations are included. Source numbering has gaps;
this is not a claim of a complete or independently verified critical edition.

## 4. Retrieval methods
BM25Okapi (k1=1.5, b=0.75) over NFC, lowercased, IAST-normalized Unicode tokens,
source lemmas, metadata, and a compact whole-passage alias. Dense uses
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, CPU, 384-dimensional normalized
embeddings and FAISS IndexFlatIP cosine search. Hybrid uses RRF k=60 and up to
50 candidates per component. No raw-score mixing or probability claim.

## 5. Experimental design
34 fixed diagnostic candidates: 20 direct/Devanagari lookups, four lemma queries,
eight English or multiple-passage queries, and two unsupported questions.
32 have draft positive judgments and are included in diagnostic aggregates.
Two without positive judgments are excluded. Zero questions are human-reviewed.
The set is development material, not a held-out test set; a joined-script issue
was fixed during development. Parameters were not optimized for reported gains.

## 6. Metrics
Binary Recall@5 and Recall@10 divide retrieved relevant IDs by all known relevant
IDs. MRR@10 uses the first relevant rank. nDCG@10 uses gain 2^grade−1 and log2
discount, normalized by the ideal ranking. Repeated IDs are deduplicated.
Missing corpus IDs invalidate an experiment. Retrieval failures are recorded;
they are not silently reported as successful zero-valued runs.

## 7. Actual results

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Evaluated |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.7812 | 0.7812 | 0.7656 | 0.7697 | 32 |
| dense | 0.7656 | 0.7812 | 0.6180 | 0.6553 | 32 |
| hybrid | 0.7969 | 0.8438 | 0.7636 | 0.7810 | 32 |

### By query category

- bm25, direct-lookup: Recall@10 = 1.0000, n = 10.
- bm25, devanagari: Recall@10 = 1.0000, n = 10.
- bm25, differing-surface-forms: Recall@10 = 1.0000, n = 4.
- bm25, english-paraphrase: Recall@10 = 0.1667, n = 6.
- bm25, multiple-passages: Recall@10 = 0.0000, n = 2.
- dense, direct-lookup: Recall@10 = 0.9000, n = 10.
- dense, devanagari: Recall@10 = 0.9000, n = 10.
- dense, differing-surface-forms: Recall@10 = 1.0000, n = 4.
- dense, english-paraphrase: Recall@10 = 0.3333, n = 6.
- dense, multiple-passages: Recall@10 = 0.5000, n = 2.
- hybrid, direct-lookup: Recall@10 = 1.0000, n = 10.
- hybrid, devanagari: Recall@10 = 1.0000, n = 10.
- hybrid, differing-surface-forms: Recall@10 = 1.0000, n = 4.
- hybrid, english-paraphrase: Recall@10 = 0.3333, n = 6.
- hybrid, multiple-passages: Recall@10 = 0.5000, n = 2.

### Experiment provenance

- bm25: [38103568d2914b53a0e9ed384cb8c9d7](../results/38103568d2914b53a0e9ed384cb8c9d7.json), 2026-11-04T06:46:28.415601+00:00.
- dense: [f1c1477b5f1145019d7c50443de24501](../results/f1c1477b5f1145019d7c50443de24501.json), 2026-11-04T06:46:44.657848+00:00.
- hybrid: [2662ea43ea7b4e0e9c2670558e4096e5](../results/2662ea43ea7b4e0e9c2670558e4096e5.json), 2026-11-04T06:46:57.926227+00:00.

## 8. Error analysis
Below are concrete missed judgments from saved rankings. The annotations themselves
need independent review. English search is especially under-supported because
the corpus contains no English translation; a multilingual model is not evidence
of Sanskrit competence. Direct lookup is easier and inflates aggregate results.

- bm25: `candidate-026` — Restraint of the activities of the mind — missed dcs-50186.
- bm25: `candidate-027` — The seer abiding in its own nature — missed dcs-50187.
- bm25: `candidate-028` — What are the five kinds of mental activity? — missed dcs-50189, dcs-50190.
- bm25: `candidate-029` — Perception inference and testimony — missed dcs-50191.
- dense: `candidate-019` — abhāvapratyayālambanā vṛttir nidrā — missed dcs-50194.
- dense: `candidate-020` — अभावप्रत्ययालम्बना वृत्तिर् निद्रा — missed dcs-50194.
- dense: `candidate-026` — Restraint of the activities of the mind — missed dcs-50186.
- dense: `candidate-027` — The seer abiding in its own nature — missed dcs-50187.
- hybrid: `candidate-026` — Restraint of the activities of the mind — missed dcs-50186.
- hybrid: `candidate-027` — The seer abiding in its own nature — missed dcs-50187.
- hybrid: `candidate-028` — What are the five kinds of mental activity? — missed dcs-50189.
- hybrid: `candidate-029` — Perception inference and testimony — missed dcs-50191.

## 9. Limitations
Small, single-text corpus; no human-reviewed qrels; no untouched test split;
no independent edition collation; no generation faithfulness measurements;
no uncertainty calibration. Near neighbors from dense search can be irrelevant.
No significance testing is justified. Floating-point rankings can vary by hardware
and dependency version. Saved manifests, model revision, and dependency snapshots
improve reproducibility but do not guarantee bit-identical results everywhere.

## 10. Future research
Human-review and expand relevance judgments; acquire attributed, reusable parallel
translations; add a second independently documented text; freeze train/dev/test
splits before model comparisons; evaluate unsupported-query abstention separately;
consider externally validated sandhi adapters and generation faithfulness review.

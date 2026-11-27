# IAST normalization and full-passage retrieval

## Implementation

Explicit IAST mode applies NFC, lowercase, ṁ→ṃ and indic-transliteration IAST→Devanagari conversion. English/Devanagari mode leaves the script unchanged; ambiguous Roman Sanskrit such as karma requires explicit IAST selection. The API returns the normalized search representation separately from the original query.

Long inputs use tokenizer-offset windows with a 128-token total budget (including special tokens) and 24-token overlap. Each source substring is re-tokenized to enforce that budget. Query and document windows use normalized embeddings. Passage score is maximum cosine across window pairs; passage IDs are deduplicated. Original full Sanskrit and translations remain unchanged, and results expose matched source-character offsets. Checkpoint/document fingerprints prevent use of stale indexes. The original benchmark mode remains available.

## Protocol and actual results

The policy was fixed before scoring 512 query IDs excluded from the three earlier experiments (1,280 prior IDs). Candidate pool: 11,694 Sanskrit passages. No model training or test-driven parameter selection was performed. IAST tests use 64 transliterations of actual Sanskrit records: this is surface lookup, not semantic question answering.

| Model | IAST raw R@10 | IAST normalized R@10 | English original R@10 | English windows R@10 |
|---|---:|---:|---:|---:|
| option2-encoder-v2 | 0.000000 | 1.000000 | 0.111328 | 0.111328 |
| option2-study | 0.015625 | 1.000000 | 0.142578 | 0.140625 |

IAST lookup improved in both models. Windowing did not improve aggregate English recall: encoder recall was unchanged, and the study projection lost one positive from the top ten (73→72 out of 512). This is a coverage fix, not evidence of universal retrieval improvement. Complete MRR/nDCG and per-query results are exported.

## Long-passage audit

Both indexes contain 11,812 windows, including 86 multi-window passages. Every source-token span was audited for coverage, every window fits the encoder budget, and returned excerpts match exact source substrings.

| Model | Long-tail probes | Original Recall@10 | Window Recall@10 |
|---|---:|---:|---:|
| option2-encoder-v2 | 86 | 0.034884 | 1.000000 |
| option2-study | 86 | 0.034884 | 1.000000 |

These probes are exact final-window excerpts from all long passages, including IDs used in previous experiments. They test tail accessibility, not independent semantic relevance. The initial fixed-query subset has fewer long examples; its results and counts are separately recorded in results.json.

## Use and reproduction

On Retrieval or Further study, select Input format and Passage handling. The UI defaults to full-passage windows. Legacy API callers default to original mode so prior evaluation scripts remain reproducible. Use input_script="iast" and passage_mode="chunked" explicitly for new clients. Saved dashboard metrics still refer to their original benchmark configuration.

Run `python scripts/evaluate_multilingual.py --build-only` to rebuild indexes without overwriting exported findings. Use `--output research/multilingual-rerun` for a separate evaluation, then inspect the new results. Run `python scripts/finalize_multilingual.py` to verify the original exported evaluation and audit indexes. Both trained model directories must already exist; no new model or dataset download is needed.

## Remaining boundaries

Explicit script selection avoids unsafe automatic language guessing. Mixed English/IAST phrases are not automatically segmented. IAST conventions beyond tested Unicode forms are not universally guaranteed. Max-window scoring can favor longer passages or match only one part of a multi-topic question. The known truncation and script-mismatch paths are addressed, but these tests do not establish expert-level Sanskrit understanding.

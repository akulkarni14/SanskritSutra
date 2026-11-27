# Option 2: final encoder experiment

## Abstract

This bounded experiment adapts multilingual MiniLM for Sanskrit–English retrieval. The measured method comparisons and training device are recorded below; outcomes may differ across runtimes. Retrieval metrics do not establish a reliable scholarly QA system.

## Research question and source

Does contrastive adaptation improve aligned English-to-Sanskrit retrieval? Itihāsa provides parallel epic passages. The pinned author dataset card declares Apache-2.0; the GitHub repository does not itself contain a licence file. See data/manifests/itihasa.json and research/option2/licence-card.md for the exact evidence and attribution. English translations are attributed upstream to M. N. Dutt. Dataset line IDs are not verse references.

## Experimental design

Training: 1,024 pairs; validation: 128 pairs; test: 512 translation queries against 11,694 Sanskrit candidates. Upstream splits are preserved; exact duplicates are removed before seeded sampling. The 256 previously inspected pilot queries are excluded from this expanded test query set. The protocol was written before training. Near duplicates and model-pretraining contamination remain possible.

Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` at `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. 384 dimensions, max 128 tokens, normalized cosine/FAISS IndexFlatIP. Only the final transformer block is trainable (1,774,464 parameters). Symmetric InfoNCE uses in-batch negatives, temperature 0.05, batch 16, AdamW learning rate 2e-5, weight decay 0.01, gradient clipping 1.0, seed 42, three epochs. Validation MRR@10 selects epoch 3. Encoder weight-change L2: 0.948832. Total experiment time: 608.1 seconds. Device: cpu. The projection comparator uses the same train/dev pairs, previously selected without these new test queries. BM25 uses normalized surface tokens, not a bilingual lexicon; hybrid uses RRF k=60 on the top ten from BM25 and trained dense.

## Metrics and actual results

One aligned positive per query. Recall measures inclusion; MRR rewards the first relevant rank; nDCG discounts ranked relevance. Other valid passages are unjudged. These metrics do not evaluate generated answers.

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| bm25 | 0.015625 | 0.015625 | 0.007454 | 0.009444 |
| base_dense | 0.031250 | 0.058594 | 0.023496 | 0.031592 |
| projection_dense | 0.068359 | 0.099609 | 0.047213 | 0.059495 |
| trained_dense | 0.054688 | 0.082031 | 0.036206 | 0.046910 |
| trained_hybrid | 0.058594 | 0.087891 | 0.032866 | 0.045700 |

The projection baseline is stronger than last-block training in this run. There is no statistical significance or general superiority claim. The original 256-candidate pilot scores are not directly comparable with this larger candidate pool.

## Script mismatch and error analysis

- devanagari_surface_lookup: Recall@10 1.000000, MRR@10 1.000000 (64 surface-lookup queries; not semantic questions).
- iast_surface_lookup: Recall@10 0.015625, MRR@10 0.015625 (64 surface-lookup queries; not semantic questions).

470 of 512 aligned positives are absent from the trained model’s top ten. error-analysis.json contains 20 actual failures with expected and top retrieved texts for inspection; no expert labeling is claimed. Likely contributors include the much larger distractor pool, script/tokenization mismatch, truncated passages, limited training data, and imperfect alignments. These are hypotheses, not measured causal attributions. Per-split truncation counts are in results.json.

## RAG and limitations

The frontend retrieves first and optionally calls locally installed Ollama. Citation IDs are checked against supplied evidence. A conservative lexical evidence gate can abstain, but is not a calibrated semantic-confidence detector. The generator is not fine-tuned; retrieval metrics do not establish answer faithfulness. This encoder experiment uses translation queries and a single training seed.

## Future work

Review alignment and relevance labels, collect independent questions, audit near duplicates, compare multiple seeds and more training data, and test hard negatives and additional trainable blocks. Do not tune on this now-inspected test set.

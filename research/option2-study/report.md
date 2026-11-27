# Optional improvements: controlled three-seed study

## Design

Three identity-initialized projection-training arms vary training data size and hard negatives. The multilingual encoder stays frozen: the earlier experiment found projection adaptation stronger than last-block training. That encoder checkpoint and its report remain unchanged. This study uses 1,024 or 4,096 train pairs, 512 dev pairs, and 512 fresh English translation queries against 11,694 Sanskrit test candidates. All 768 previously inspected query IDs are excluded. Upstream splits, exact deduplication and seed-42 sampling are unchanged.

Each arm uses seeds 42, 43 and 44, 20 epochs, batch 32, AdamW learning rate .001, weight decay .01 and temperature .05. The shared 384×384 bias-free projection starts at identity. Maximum token length is 128. Each checkpoint is selected by dev MRR@10; a candidate is selected across all runs by that same dev criterion before test scoring. This repeated dev selection can be optimistic. Protocol and individual histories are exported.

Hard negatives are mined exclusively among training records with base cosine similarity. Self matches and near duplicates (English cosine ≥.90 or Sanskrit cosine ≥.98) are excluded. The forward contrastive denominator includes the mined negatives; the reverse direction uses in-batch negatives. Negatives already present in a batch are masked to avoid duplicating known positives. Similarity filters do not prove irrelevance: these negatives remain unjudged.

## Actual results

| Arm | Recall@5 mean ± SD | Recall@10 mean ± SD | MRR@10 mean ± SD | nDCG@10 mean ± SD |
|---|---:|---:|---:|---:|
| small_inbatch | 0.085286 ± 0.011106 | 0.111328 ± 0.003383 | 0.053172 ± 0.005920 | 0.066821 ± 0.004061 |
| large_inbatch | 0.108724 ± 0.002983 | 0.144531 ± 0.008950 | 0.070816 ± 0.004811 | 0.088126 ± 0.005637 |
| large_hard_negative | 0.103516 ± 0.011880 | 0.132812 ± 0.008950 | 0.065695 ± 0.003136 | 0.081529 ± 0.004498 |

Pretrained baseline on these same queries: {'recall@5': 0.052734375, 'recall@10': 0.076171875, 'mrr@10': 0.037206256200396824, 'ndcg@10': 0.04621762911740426}. Original projection on these same queries: {'recall@5': 0.080078125, 'recall@10': 0.11328125, 'mrr@10': 0.04714239211309523, 'ndcg@10': 0.06250152417542448}.

Validation-selected candidate: **large_inbatch-seed43**, epoch 5; test metrics: {'recall@5': 0.10546875, 'recall@10': 0.13671875, 'mrr@10': 0.06681392609126985, 'ndcg@10': 0.08337017420956103}.

More training pairs improved mean retrieval in this study. Mined hard negatives underperformed the larger in-batch arm. No significance claim is made. SD is sample standard deviation over only three seeds, not a confidence interval. Paired seed differences are exported separately. Fixed splits mean this measures training-order variability, not dataset-sampling variability. The prior reports used different query sets, so their numbers must not be compared directly. The larger-data arm also takes more optimizer steps at the same epoch count; this is not an equal-compute ablation.

## Limitations

The query text remains an upstream translation, not an independently authored natural-language question. One aligned positive does not establish exhaustive relevance across the corpus.

The stronger candidate can be tried at `/study`; the original Retrieval page intentionally preserves the encoder experiment. Neither model is a reliable general Sanskrit QA system. No new dataset licence or source was introduced: the pinned Itihāsa author card declares Apache-2.0; source attribution and licence evidence remain in the submission.

Experiment wall time: 250.9 seconds on CPU. Verification reloaded the selected checkpoint, matched 32 document vectors, reproduced all 512 query metrics and checked the actual study-search API.

## Next work

Investigate false-negative labels, author independent questions, and use a new held-out evaluation before further tuning. Run the notebooks on the assignment Colab hardware if required.

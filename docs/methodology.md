# Option 2 methodology

The primary experiment learns Sanskrit–English alignment from Itihāsa parallel pairs.
The multilingual MiniLM base encoder is compared with a shared projection and last-transformer-block fine-tuning.
Selection uses development MRR, not test scores. Source splits and exact-duplicate exclusions are recorded in manifests.

The final encoder evaluation uses 512 English queries against 11,694 Sanskrit candidates.
See [the measured report](../research/option2-encoder/report.md) for protocol, scores and errors.
The optional study evaluates three projection configurations across three seeds on a fresh query set.

Embeddings are normalized; cosine retrieval uses FAISS or matrix scoring for window indexes.
Explicit IAST conversion and overlapping token windows preserve full display text.
Source-derived lookup diagnostics are not independent semantic-question evaluation.

The separate semantic benchmark contains 20 AI-authored questions: six development, twelve test and two unsupported.
Its pooled graded relevance labels are provisional, not expert validation.
Translation-assisted retrieval uses existing attributed English text; it does not update encoder weights.
See [semantic search](semantic-search.md) for selection, pooling bias, measured failures and reproduction.

Metrics deduplicate returned IDs, exclude queries without positive judgments, and support multiple relevant passages.
Recall and MRR use binary relevance; nDCG uses graded exponential gain.

Local Mistral is an optional inference model, not the fine-tuned model.
Only the embedding encoder/projection is trained. Citation-ID validation does not establish semantic faithfulness.

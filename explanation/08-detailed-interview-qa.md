# Assignment interview questions and answers

This guide prepares you to explain the Option 2 assignment: multilingual embedding training for Sanskrit-English retrieval. Answers use the implemented code and saved experiment results. Read the short answer aloud first, then use the technical explanation when the interviewer asks for more detail.

Use the first-person answers as practice wording. For questions about your personal contribution, time spent, or use of assistance, describe your actual experience. Understanding the code is more valuable than memorizing sentences.

## How to prepare

For a first pass, focus on questions 1-6, 13-19, 28-37 and 55-60. Then rehearse the code exercises and demonstration at the end.

Start most answers with the decision or result, explain the mechanism, and finish with one relevant tradeoff. Avoid listing every library before explaining the problem.

## A. Project overview

### 1. Tell me about your assignment in one minute.

**Suggested answer:** “I built a Sanskrit-English retrieval experiment using aligned passages from Itihasa. I compared a pretrained multilingual MiniLM encoder, a trained projection layer, and fine-tuning the encoder's last transformer block. I selected checkpoints using validation MRR and evaluated them against a fixed candidate pool.

“I also built a FastAPI and React demo that shows Sanskrit passages, attributed translations and original-source links. Later experiments addressed IAST input, long passages and conceptual English questions. An optional Ollama model explains retrieved evidence. The main learning was that a small projection performed better than last-block fine-tuning in the recorded comparison, so I investigated training size and negative examples.”

**Follow-up:** Be ready to state exactly which weights changed and which evaluation produced each number.

### 2. What problem does the project solve?

It lets a user search a Sanskrit passage collection using English or Sanskrit input, then inspect the actual source. This is useful when the user knows an idea or translation but cannot recall the Sanskrit wording.

The research question is whether adapting multilingual embeddings improves aligned English-to-Sanskrit retrieval. The demo makes that research inspectable through source links, result tables and error examples.

### 3. How is this different from a generic chatbot?

Retrieval is independently implemented and evaluated. A user can search without enabling answer generation, and every result has an indexed passage ID and source link.

The generator is an optional downstream component. The project evaluates ranking quality, while generated-answer quality is a separate concern.

### 4. Explain the architecture.

The React frontend sends a query and processing options to FastAPI. Pydantic validates the request. A retrieval service loads a saved SentenceTransformers checkpoint, encodes the query and ranks stored passage vectors. Results include source records and attributed translations.

Training and evaluation run as independent Python scripts. JSONL stores prepared pairs, JSON stores manifests/results, and NumPy files store vectors. Optional generation uses a provider adapter.

**Code:** [main.py](../backend/app/main.py), [option2_demo.py](../backend/app/option2_demo.py), [App.tsx](../apps/web/src/app/App.tsx).

### 5. What are the three most important contributions?

1. A reproducible comparison between pretrained, projection-trained and partially fine-tuned embeddings.
2. Source-preserving retrieval with explicit IAST handling and overlapping windows for long passages.
3. Inspectable evaluation and a working interface showing real rankings, failure cases and source attribution.

The conceptual-query experiment adds a separate comparison of direct Sanskrit retrieval and English-translation-assisted search.

### 6. What did you actually train?

The projection baseline learns a shared 384-by-384 matrix while the encoder stays fixed. The main experiment updates the final transformer block of multilingual MiniLM and freezes earlier blocks. The optional multi-seed study trains projection variants.

Mistral remains an installed explanation model. No Mistral fine-tuning is part of these embedding experiments.

## B. Dataset and preparation

### 7. What does the Itihasa dataset contain?

It contains Sanskrit passages aligned with English translations from the Ramayana and Mahabharata. The downloaded collection contains 93,030 aligned pairs. The dataset authors attribute the English translations to M. N. Dutt.

An aligned pair is the supervision signal: the English text should retrieve the corresponding Sanskrit text. Alignment can contain errors, so it is a useful training signal rather than proof of perfect equivalence.

### 8. Why did you use this dataset?

The task needs bilingual supervision, and aligned Sanskrit-English text provides positive pairs without requiring a new manually labeled training corpus. It also provides source splits and line identifiers that can be preserved for reproducibility.

A consequence is that the primary evaluation resembles translation retrieval. General research questions require an additional benchmark.

### 9. How did you check provenance and licensing?

The downloader pins the source GitHub revision and checks expected Git blob hashes for the source files. A source manifest records URLs, SHA-256 hashes, attribution and retrieval metadata.

The Apache-2.0 declaration comes from the author's pinned dataset card. The GitHub repository itself has no separate licence file, so the manifest records the precise basis of that declaration.

**Code:** [download_itihasa.py](../scripts/download_itihasa.py), [source manifest](../data/manifests/itihasa.json).

### 10. How did you clean the data?

Preparation checks that Sanskrit and English files have equal line counts, normalizes Unicode to NFC, collapses whitespace, removes empty records and removes exact duplicates based on either Sanskrit text or case-folded English text.

It preserves original source split/line information and writes prepared JSONL separately from the downloaded source files. A seeded shuffle makes the selected subset reproducible.

### 11. How did you prevent train-test leakage?

Exact duplicate removal runs across the full source splits before sampling. Test receives priority, then development, then training, so a duplicate is not retained in a lower-priority split.

The main evaluation also excludes the 256 pilot query IDs that had already been inspected. Training and development pairs are checked against the projection comparator so the comparison uses matching data.

Near duplicates and possible pretraining overlap require separate audits; exact matching does not detect them.

### 12. What are the train, validation and test sizes?

| Experiment | Training pairs | Validation pairs | Evaluated queries | Candidate passages |
|---|---:|---:|---:|---:|
| Projection pilot | 1,024 | 128 | 256 | 256 |
| Main encoder comparison | 1,024 | 128 | 512 | 11,694 |
| Optional study | 1,024 or 4,096 | 512 | 512 fresh queries | 11,694 |
| Conceptual diagnostic | No new gradient training | 6 questions | 12 test questions | 11,694 |

Two additional conceptual questions are unsupported diagnostics. The query count and candidate count are different: a query is an evaluation request; a candidate is a passage it could retrieve.

### 13. Why use only a subset for training?

The bounded subset made it practical to train, inspect failures and compare approaches with limited compute. Matching train/dev data across the main comparison also makes the experimental question clearer.

The tradeoff is limited adaptation data. The optional study tests a larger training subset rather than assuming more data will help.

### 14. Are passage IDs verse numbers?

No. IDs encode the dataset split and original line number. They provide stable links to the pinned source records.

A dataset line may not correspond to a canonical verse. The interface therefore exposes record provenance rather than inventing verse identifiers.

## C. Embeddings and model architecture

### 15. What is an embedding?

An embedding is a fixed-length numeric representation of text. Here each passage becomes a vector with 384 values. The retrieval system compares query and passage vectors to produce a ranking.

The training objective encourages aligned English and Sanskrit texts to receive similar representations. Vector similarity is a ranking signal, not a probability that a result answers the question.

### 16. Why did you choose multilingual MiniLM?

The chosen model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. It provides a compact multilingual sentence-embedding starting point and supports CPU-based experimentation.

Its multilingual pretraining motivates testing it, but Sanskrit quality must be measured on the actual task. The base retrieval scores are the empirical starting point.

**Architecture detail:** the saved encoder pipeline contains a transformer and mean pooling. The pooled embedding dimension is 384.

### 17. What does pooling do?

The transformer returns a vector for each token. Mean pooling combines the relevant token representations into one sentence/passage representation, accounting for padding through the attention mask.

A passage may contain a variable number of tokens, but the resulting embedding always has the same dimension. The saved model uses mean pooling rather than treating an arbitrary token as the complete passage vector.

### 18. What is a bi-encoder, and is this one?

A bi-encoder independently encodes a query and each document, then compares the resulting vectors. In this project the two sides share the same encoder weights.

Document embeddings can be computed ahead of time. A new query therefore requires query encoding plus vector comparison. A cross-encoder would jointly process each query-document pair, which can model finer interactions but usually costs more at retrieval time.

### 19. What exactly does the projection learn?

For an encoder embedding x, the projection computes Wx, then normalizes it. W is a 384-by-384 bias-free matrix shared between English and Sanskrit.

It begins as the identity matrix, so training starts from the base embedding geometry. Learning changes which combinations of embedding directions matter for alignment.

**Parameter count:** 384 × 384 = 147,456 trainable weights.

### 20. Is projection training the same as encoder fine-tuning?

Both update learned parameters, but the updated parameters are in different places. Projection training changes an added matrix over frozen encoder features. The encoder experiment changes the internal final transformer block.

I describe them separately because the compute cost, adaptation capacity and effect on token-level representations differ.

### 21. Why fine-tune only the last block?

It bounds the number of updated parameters and allows adaptation while retaining earlier pretrained representations. In this run, 1,774,464 parameters are trainable.

This was a practical experimental choice for a small dataset. Updating more blocks might help or hurt, so it would need a controlled comparison using development data.

### 22. What is the difference between freezing weights and model.eval()?

Setting `requires_grad=False` prevents parameter gradients from being tracked for updates. `eval()` changes the behavior of layers such as dropout; it does not disable gradients by itself.

The training script freezes parameters, sets the overall model to evaluation behavior, then sets the selected final block to training behavior. It supplies only trainable parameters to the optimizer. This makes the distinction important to understand when reading the loop.

### 23. Why normalize embeddings?

Normalization divides a vector by its L2 norm. For unit-length vectors, the dot product equals cosine similarity.

That makes comparisons focus on direction rather than vector magnitude, and lets FAISS inner-product search implement cosine ranking. It does not calibrate scores into probabilities.

### 24. What are tokenization challenges for Sanskrit?

A word can be split into multiple model subword tokens. Sanskrit morphology, compounds and different writing conventions may create long or fragmented token sequences. Character count is therefore a poor substitute for token count.

The project measures token lengths and tests script conversion. It does not implement a complete Sanskrit morphological analyzer.

## D. Training details and mathematics

### 25. Explain your contrastive loss.

For a batch of aligned English and Sanskrit embeddings, I compute all pairwise similarities. The correct aligned pairs lie on the diagonal of the similarity matrix.

Cross-entropy encourages each English text to assign a higher score to its matching Sanskrit passage than to other batch passages. I repeat the objective in the reverse direction and average the two losses.

```python
q = normalize(english_embeddings)
d = normalize(sanskrit_embeddings)
logits = q @ d.T / temperature
labels = arange(batch_size)
loss = (cross_entropy(logits, labels)
        + cross_entropy(logits.T, labels)) / 2
```

**Code:** [encoder_training.py](../backend/app/encoder_training.py).

### 26. What are the matrix dimensions?

With batch size 16, English embeddings are 16 × 384 and Sanskrit embeddings are 16 × 384. Multiplying Q by D transpose produces a 16 × 16 score matrix.

For each query row there is one aligned positive and 15 in-batch competitors. The labels are integers 0 through 15 representing diagonal positions.

### 27. Why use symmetric loss?

English-to-Sanskrit and Sanskrit-to-English directions both provide supervision for the shared representation space. Averaging their cross-entropies discourages training from optimizing only one retrieval direction.

The main reported task remains English-to-Sanskrit retrieval. A symmetric objective alone does not constitute an evaluated reverse-direction benchmark.

### 28. What is temperature, and why use 0.05?

Temperature scales the similarity logits before cross-entropy. Lower temperature sharpens relative score differences; higher temperature makes the distribution softer.

The implementation uses 0.05. I would describe it as the chosen experimental setting rather than an established optimum, because this assignment did not include a temperature sweep.

Very low temperature can amplify difficult or noisy examples and change gradient behavior.

### 29. What optimizer and hyperparameters did you use?

For the main encoder run: AdamW, learning rate 2e-5, weight decay 0.01, batch size 16, three epochs, temperature 0.05, gradient clipping at 1.0 and seed 42.

For the projection study: AdamW, learning rate 0.001, weight decay 0.01, batch size 32, 20 epochs and seeds 42, 43 and 44.

The higher projection learning rate applies to a small newly trained matrix. The encoder rate is lower because it updates pretrained transformer parameters.

### 30. What is an epoch, and how many optimizer steps did the main run use?

An epoch is one pass over the training examples. With 1,024 pairs and batch size 16, an epoch has 64 batches. Three epochs therefore give 192 optimizer updates in the implemented loop.

This calculation assumes the recorded configuration. The script skips a final batch smaller than two, but 1,024 is exactly divisible by 16.

### 31. Why use AdamW and gradient clipping?

AdamW combines adaptive updates with decoupled weight decay. Weight decay discourages unnecessarily large weights, although it does not guarantee good generalization.

Gradient clipping limits the combined gradient norm before the optimizer step. It reduces the effect of unusually large updates. The project uses a norm limit of 1.0 for encoder training.

### 32. How did you select a checkpoint?

After each epoch, the script evaluates development retrieval MRR@10. It retains the parameters from the epoch with the best development score. The main run selected epoch 3.

Test metrics are calculated after checkpoint selection. Choosing an epoch because its test score is highest would use test information for model selection.

### 33. How do you know the encoder was actually updated?

The code freezes earlier parameters, enables gradients on the last block, and optimizes those parameters. It saves the block before training and computes its weight-change L2 norm afterward.

The recorded norm is approximately 0.948832, so those weights changed. Verification then reloads the checkpoint and checks vector/metric agreement. A nonzero weight change proves an update occurred; it does not by itself prove improved generalization.

### 34. What are hard negatives?

They are nonpositive passages that the current representation considers similar to a query. They can teach finer distinctions than unrelated examples.

The study mines them only from training records using base cosine similarities. It excludes self matches and near duplicates, then adds the mined negatives to the forward contrastive denominator.

**Code:** [research_extensions.py](../backend/app/research_extensions.py).

### 35. What is a false negative?

A false negative is treated as a negative during training even though it is semantically relevant. Similar passages about the same character or event may both be valid.

The mining filters reduce obvious duplicates but cannot prove irrelevance. Noisy hard negatives can push useful neighbors apart, which is one possible explanation for underperformance.

## E. Evaluation and interpreting results

### 36. What were the main results?

All rows below use the same main comparison: 512 translation queries and 11,694 Sanskrit candidates.

| Method | Recall@10 | MRR@10 |
|---|---:|---:|
| BM25 | 0.015625 | 0.007454 |
| Pretrained dense | 0.058594 | 0.023496 |
| Projection baseline | 0.099609 | 0.047213 |
| Fine-tuned encoder | 0.082031 | 0.036206 |
| Fine-tuned hybrid | 0.087891 | 0.032866 |

The fine-tuned encoder improved over the pretrained baseline, but projection performed best in this comparison.

**Source:** [main report](../research/option2-encoder/report.md).

### 37. How large was the improvement?

Fine-tuned Recall@10 increased from 5.8594% to 8.2031%, an increase of about 2.34 percentage points or 40% relative to the baseline.

Because there is one judged positive per query, those values correspond to 30 of 512 positives retrieved by the base model and 42 by the trained encoder. Projection retrieved 51.

Always distinguish percentage-point improvement from relative percentage improvement, and report the absolute level too.

### 38. Why did projection outperform fine-tuning?

The observed comparison favors projection. A plausible explanation is that the smaller matrix adapts alignment while preserving pretrained features, which can be helpful with limited data. Updating more parameters can also be more sensitive to learning rate, noisy pairs and training duration.

However, the experiment does not establish which factor caused the difference. The methods also have different optimization configurations. I would test multiple encoder seeds, learning rates and trainable-block choices before claiming a general rule.

### 39. Is that result a failure?

It is useful experimental evidence. The goal includes comparing approaches and learning which design works under the available constraints.

The encoder improved over base retrieval, while the simpler adaptation performed better. That supports investigating the projection and larger-data study rather than hiding the stronger comparator.

### 40. Why is Recall@10 still relatively low?

The model must identify an aligned Sanskrit passage among 11,694 candidates using an English query. Only 1,024 training pairs are used in the main run. Script mismatch, imperfect alignments, tokenization and limited cross-language adaptation may contribute.

The evaluation also has one aligned positive even when other passages could be relevant. I would analyze failed cases by category before attributing the entire error to one cause.

The recorded result is 470 of 512 aligned positives outside the trained model's top ten.

### 41. Define Recall@k, MRR@10 and nDCG@10.

Recall@k is the fraction of judged relevant passages retrieved in the first k results.

MRR@10 uses the reciprocal rank of the first relevant result within the top ten, then averages over queries. A first relevant result at rank four contributes 0.25.

nDCG@10 sums graded relevance gains with logarithmic rank discounts, then divides by the ideal ranked gain. The implementation uses gain 2^grade - 1.

With one positive per query, Recall@k acts as a hit indicator. With multiple positives it measures how much of the relevant set was recovered.

### 42. Give a metric example.

Suppose A and B are relevant and the returned order is X, A, Y, B.

Recall@5 is 2/2 = 1. MRR@10 is 1/2 = 0.5. nDCG is below its ideal value because relevant results were not both placed first.

If the system returns fewer than five results, the recall denominator is still the number of relevant passages. A smaller result list does not redefine the ground truth.

### 43. How do you handle queries with no positive labels?

The metric function returns None when there are no positively judged relevant passages. The evaluator excludes these queries from relevance metrics and records the exclusion.

The two unsupported conceptual questions are diagnostics. A retriever returning some nearest neighbors for them does not prove those neighbors answer the question.

### 44. Why does the hybrid improve recall but reduce MRR?

Recall asks whether the positive appears within the cutoff. MRR is sensitive to the rank of the first positive.

In the main results, fusion finds a few more positives within the top ten, but can push previously high-ranked positives downward. Therefore recall can increase while MRR decreases. Hybrid is not guaranteed to dominate its components.

### 45. Why is BM25 weak for English-to-Sanskrit retrieval?

The main baseline indexes normalized Sanskrit surface tokens. It has no bilingual dictionary to map English meanings into Sanskrit words, so shared lexical evidence is limited.

It is useful as a simple lexical baseline, but it is not a strong bilingual lexical system. The separate conceptual experiment also tests BM25 over the existing English translations.

### 46. What is reciprocal rank fusion?

RRF combines ranked lists by giving an item a contribution of 1/(k + rank) from each list. Weighted RRF multiplies each contribution by a nonnegative method weight.

This uses ranking positions rather than directly adding BM25 and cosine scores with different scales. The project uses k = 60. The original main hybrid fuses top-ten lists; conceptual search uses deeper candidate rankings and configurable weights.

### 47. What did the optional multi-seed study show?

Across three seeds, mean Recall@10 was 0.111328 for 1,024-pair in-batch training, 0.144531 for 4,096-pair in-batch training, and 0.132812 for 4,096-pair hard-negative training.

More data helped in this study. Hard negatives did not beat the larger in-batch arm. Increasing data also increased optimizer steps at the same epoch count, so compute and data size are not fully separated.

The selected individual model was large_inbatch-seed43, epoch 5, with test Recall@10 of 0.136719. The group mean of 0.144531 is not that individual checkpoint's score.

### 48. Why can't you compare every report's score directly?

The pilot, main comparison, study and multilingual diagnostic use different query selections or candidate settings. The conceptual evaluation also changes the query type and relevance labels.

A valid comparison holds the task and pool constant. For example, compare projection with encoder inside the main result table, or compare the three study arms on their shared query set.

### 49. Did you show statistical significance?

The optional study reports means, sample standard deviations and paired seed differences. It does not establish statistical significance.

Three seeds offer a limited view of training-order variability with fixed data. A stronger study would include more repetitions and a suitable paired uncertainty analysis, chosen before drawing stronger claims.

### 50. What would you improve about the evaluation?

I would collect a larger independently authored question set and have readers judge blinded candidate pools, with explicit handling of multiple relevant passages and disagreements. I would reserve a fresh test set for future changes.

I would also audit near duplicates and report results by query category, passage length and script. This helps separate model failure, data noise and evaluation-label incompleteness.

## F. Sanskrit and long passages

### 51. What is the difference between Devanagari and IAST?

Devanagari is a script used to write Sanskrit. IAST represents Sanskrit using Roman letters and diacritics.

Transliteration changes the writing representation, not the language or meaning. The system uses an existing transliteration library, and displays the normalized search form separately from the user's original query.

### 52. Why require explicit IAST selection?

Roman text can be English, Sanskrit, or a mixture. A word such as “karma” is ambiguous from its characters alone.

The explicit option gives a predictable conversion rule. Auto mode preserves English/Devanagari input. Mixed-language segmentation would need additional handling and evaluation.

### 53. What did the IAST experiment prove?

On 64 surface-lookup probes in the multilingual diagnostic, normalized IAST achieved Recall@10 of 1.0 for both tested models. The encoder's raw-IAST recall on that specific diagnostic was zero.

These probes transliterate actual indexed Sanskrit records, so they demonstrate script-normalized lookup. They do not show that arbitrary Sanskrit questions are answered perfectly.

The original encoder report used a different diagnostic subset, so its raw IAST score differs.

### 54. How did you handle long passages?

The model uses a 128-token total budget. I split long text into overlapping windows, with default overlap 24 tokens, account for special tokens and re-tokenize each substring to confirm it fits.

Each window stores exact source-character offsets. I encode query and document windows, take the maximum similarity for each passage and return unique passage IDs with matched excerpts.

**Code:** [multilingual.py](../backend/app/multilingual.py).

### 55. Why store character offsets instead of decoding token IDs?

Offsets identify the exact substring in the original text. Decoding token IDs can change whitespace or writing details and is less suitable when presenting a source quotation.

The code also accounts for combining characters at window boundaries. The displayed full source remains unchanged.

### 56. Did windowing improve semantic accuracy?

It improved access to long-passage tails. On 86 exact tail probes, Recall@10 rose from approximately 0.034884 to 1.0 for both models.

On the separate 512 English-query diagnostic, encoder Recall@10 stayed at 0.111328. Study retrieval changed from 0.142578 to 0.140625. Therefore the measured improvement is coverage of tail text; aggregate English semantic recall did not improve in that experiment.

### 57. What are the downsides of maximum-window scoring?

A long passage has more opportunities to produce a high-scoring window. A result may also match only one part of a multi-part query.

Alternatives to investigate include aggregating several strong windows, applying length-aware scoring, or reranking a short candidate list jointly with the query. Those would require validation rather than assuming they are improvements.

## G. Conceptual search and RAG

### 58. What was the conceptual-question improvement?

I indexed attributed English translations as metadata and returned their linked Sanskrit records. This helps an English query match English evidence while still exposing the Sanskrit source.

The experiment compares six ranking configurations on six development and twelve test questions. Development MRR selected translation-dense retrieval. Its test Recall@10 was approximately 0.6222, versus 0.0792 for direct Sanskrit-window retrieval.

This is a pipeline improvement on a small question set, not another round of encoder fine-tuning.

### 59. Were the conceptual questions written by human experts?

They were AI-authored before passage inspection, with provisional AI-reviewed relevance judgments. They are independently phrased relative to the source translations, but that is different from independent human authorship or expert validation.

The distinction matters because small pooled judgments can be incomplete or biased. I would use this experiment as a diagnostic and follow it with broader independent evaluation.

### 60. Why didn't you select the method with the highest test Recall@10?

Translation-weighted retrieval had higher test Recall@10, around 0.6778. The deployed policy was selected earlier using development MRR@10, which chose translation-dense retrieval.

Changing the selected policy after seeing test results would turn the test set into a tuning set. Also, higher recall does not imply better first-hit ranking: the methods have different MRR values.

### 61. Would English translation lookup cause evaluation leakage?

If the indexed English translations are also used verbatim as English test queries, retrieval can exploit exact matches. That would not fairly measure conceptual generalization.

The translation-assisted experiment therefore uses separately phrased conceptual questions. The original translation-query benchmark remains a separate task and is not used to claim this improvement.

### 62. Explain the RAG pipeline.

A request retrieves actual source passages first. A conservative evidence gate chooses eligible passages, and a provider receives the query plus up to three selected evidence records.

The provider returns structured JSON containing an interpretation, citation IDs and an abstention flag. The backend validates that output and checks citation membership before displaying it.

**Code:** [option2_demo.py](../backend/app/option2_demo.py), [generation.py](../backend/app/generation.py).

### 63. How does the evidence gate work?

It removes a small English stopword set, tokenizes the query and passage text, and requires at least two overlapping query tokens. It selects up to three qualifying passages.

This is a lexical heuristic. It can reject a good paraphrase with little overlap, or accept shared words without full support. It is deliberately described as a gate rather than a calibrated confidence model.

### 64. What do citation checks guarantee?

They guarantee that the returned citation IDs are among the passages supplied to the model. Unknown IDs or an empty interpretation cause abstention.

A model can cite a real passage and still misinterpret it. Semantic faithfulness needs a separate evaluation of the claims against the cited evidence.

### 65. What happens if Ollama fails or generation is disabled?

The API retains retrieved evidence and returns a clear generation status: disabled, abstained, generated or unavailable. The frontend displays that status and still lets the user inspect sources.

The Ollama adapter checks for an installed model, uses a loopback endpoint and validates structured output. A separate compatible-provider adapter exists for configured hosted endpoints.

### 66. How did you handle structured-output compatibility?

The Ollama adapter sends a JSON schema. A code comment records a compatibility issue with large bounded repetitions in some grammar parsers.

The adapter removes the large string/item bounds from the provider-facing schema, then enforces the limits in Python through the strict output model. This keeps the application validation while avoiding that parser issue.

**Personal explanation:** discuss this as an implementation detail you can trace in code. Only describe it as an issue you personally debugged if that matches your experience.

## H. Software engineering and deployment

### 67. Why use FastAPI and React?

FastAPI supports typed request validation and documented HTTP endpoints around the Python ML stack. React provides interactive search, stateful feedback and experiment views, while TypeScript describes the expected API data.

Keeping the frontend separate lets training and evaluation run without a browser. It also prevents provider credentials from being placed in frontend code.

### 68. What is FAISS doing here?

Original-mode retrieval uses FAISS IndexFlatIP for exact inner-product search over normalized stored vectors. The service constructs this index from documents.npy when it loads.

Window retrieval uses NumPy matrix operations and passage aggregation. I would not say that every search path uses FAISS or that there is a persisted FAISS index file.

### 69. How would this scale to millions of passages?

The current original index performs exact vector comparison, and window search also compares against all stored windows. At a larger scale I would measure latency, then investigate approximate indexes, batched encoding, bounded candidate retrieval and reranking.

Approximate search trades recall against speed/memory, so index quality would need measurement against an exact-search reference.

For scale intuition, 11,694 float32 vectors of dimension 384 require about 18 MB for vector values alone. One million such vectors require about 1.54 GB, before text, model weights, windows and index overhead.

### 70. What limits concurrent serving?

The current retrieval service protects shared state with a lock, and the main search operations execute inside that lock. This is simple but serializes retrieval per service instance.

Multiple worker processes could duplicate model memory. I would profile throughput, separate immutable index loading from per-query work, consider batching, and decide worker/model placement based on measured memory and latency.

### 71. How do you prevent stale indexes?

A fingerprint combines model artifacts and source document/vector files. Window manifests record the expected fingerprint and processing version. Translation manifests additionally include checksums for translation index files.

If the model changes, embeddings generated by the old model may be incompatible. The service rejects mismatched derived artifacts so they can be rebuilt.

### 72. Is the health endpoint a complete readiness check?

No. It reports service status and checks for a result artifact; it does not fully load every model and index.

For a deployment I would distinguish process liveness from model/index readiness and add a bounded warm-up retrieval or explicit artifact validation to readiness checks.

### 73. What security controls exist, and what would a public service need?

The application validates request shape and length, restricts configured browser origins, keeps credentials on the backend and limits the Ollama adapter to a loopback HTTP endpoint. It avoids returning internal stack traces.

A public service would also need measured resource limits, rate limiting, appropriate authentication, production CORS/TLS configuration and monitoring. The current Content-Length check is not a complete streamed-body size limit, and CORS is not authentication.

### 74. How do you test the project?

Backend tests cover data preparation, contrastive gradients, metrics, request validation, script/window behavior, ranking fusion and citation handling. Frontend tests cover API-driven rendering, errors, search options, themes and result tables. Browser tests exercise the running interface and API.

Verification scripts separately reload checkpoints, regenerate vector samples, recompute metrics and compare API rankings with saved results. Packaging checks run against an extracted ZIP.

Mention test counts only when you have the corresponding run record; the kinds of checks matter more than memorizing a count.

### 75. How is the work reproducible?

Source revisions, file hashes, split seeds, query IDs, model revisions, training settings and checkpoint selection criteria are recorded. Protocols and results distinguish data preparation, training and scoring.

Runtime and library differences can still affect numeric behavior. Reproducibility here means a traceable workflow with verification checks, rather than assuming every machine must produce identical floating-point values.

## I. Practical judgment and ownership

### 76. What is a good example of problem solving in this project?

A strong code-backed example is the IAST mismatch. The raw representation had poor surface retrieval, explicit conversion aligned the query script with indexed Sanskrit, and a separate test confirmed the change.

Another is long-passage handling: identify the token-budget problem, preserve original offsets, implement overlapping windows, and evaluate tail coverage separately from general query performance.

Describe the symptom, hypothesis, implementation and observed test result. Avoid inventing a debugging timeline or claiming a cause beyond the measurements.

### 77. How did you use compute efficiently?

Projection experiments cache fixed encoder embeddings and optimize a small matrix. Main encoder training updates one block rather than every parameter. Scripts reuse complete checkpoints explicitly, and the serving layer encodes indexed documents ahead of requests.

Efficiency is a tradeoff: the small data and limited adaptation keep experiments feasible, but they also bound model quality.

### 78. If given one more week, what would you prioritize?

First, improve evaluation evidence: a fresh independently authored question set, more reliable relevance judgments, and error categories. Then use development data to compare a few targeted training changes, such as a learning-rate sweep, more training pairs or another trainable block.

I would optimize serving after measuring the actual bottleneck. This sequence avoids improving a metric whose labels or interpretation are still unclear.

### 79. What would you do differently from the start?

I would define the translation-retrieval and conceptual-question tasks separately at the beginning, reserve a fresh test set for each, and specify compute budgets alongside model comparisons.

I would keep baseline and advanced methods reproducible under identical candidate pools. That makes it easier to interpret whether a change improves alignment, metadata use, or input coverage.

### 80. How should you answer questions about AI assistance and your contribution?

Use a truthful account of your workflow. A suitable structure is: “I used [tools you actually used] for [tasks they actually supported]. I personally [work you actually performed]. I verified [checks you can explain], and I can walk through [specific code and decisions].”

Do not claim sole unaided authorship if assistance was used. The strongest preparation is being able to explain and modify the loss, data split, ranking and evaluation code yourself.

### 81. What if you do not know an answer?

Separate what you know from what you would investigate: “I haven't measured that in this experiment. My expectation is X because Y. I would test it by holding A constant and comparing B using the development split.”

For an unfamiliar library detail, explain the surrounding mechanism and how you would verify the implementation. Avoid guessing a benchmark, a licence term or an unrun experiment.

## J. Likely coding and whiteboard questions

### 82. Write Recall@k and MRR@k.

```python
def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return None
    ranked = list(dict.fromkeys(retrieved))
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)

def reciprocal_rank_at_k(retrieved, relevant, k):
    if not relevant:
        return None
    ranked = list(dict.fromkeys(retrieved))
    return next(
        (1.0 / rank
         for rank, pid in enumerate(ranked[:k], 1)
         if pid in relevant),
        0.0,
    )
```

Explain the empty-label convention and duplicate handling. Mean reciprocal rank averages reciprocal-rank values across eligible queries.

### 83. Show how to freeze everything except the last block.

```python
for parameter in model.parameters():
    parameter.requires_grad_(False)

last_block = model[0].auto_model.encoder.layer[-1]
for parameter in last_block.parameters():
    parameter.requires_grad_(True)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=2e-5,
    weight_decay=0.01,
)
```

The attribute path assumes the project's encoder architecture. For another architecture, inspect its module tree rather than reusing this path blindly.

### 84. How would you prove only intended weights changed?

Save copies of selected and frozen parameter tensors, run a training step, then compare the tensors. Check that selected parameters receive finite gradients and change after the optimizer step, while frozen parameters remain equal.

The current tests check the trainable-block configuration and contrastive gradients; the run records last-block weight change. A before/after assertion for every frozen tensor would be an additional stronger check.

### 85. Show the key steps of a training iteration.

```python
optimizer.zero_grad()
vectors = model(tokenized_batch)["sentence_embedding"]
english, sanskrit = vectors[:batch_size], vectors[batch_size:]
loss = contrastive_loss(english, sanskrit)
loss.backward()
torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
optimizer.step()
```

Zeroing prevents unwanted gradient accumulation. Backward computes gradients. Clipping bounds their norm. Step updates parameters. Evaluation uses no optimizer update.

### 86. How would you debug “training loss decreases but retrieval gets worse”?

Check whether training and inference use the same tokenizer, pooling, normalization and checkpoint. Check data alignment and split leakage. Compare validation retrieval after each epoch, rather than treating training loss as the target metric.

Then investigate overfitting, overly aggressive updates, noisy negatives and mismatch between in-batch competition and the full retrieval pool. Select future changes using development data.

### 87. How would you debug a good saved score but wrong API rankings?

Verify the active run path, checkpoint hash, document ordering and index fingerprint. Compare the actual query normalization and passage mode with the benchmark. The frontend defaults to chunked retrieval while the original API/benchmark path defaults to original mode.

Re-encode a small vector sample and compare direct rankings with an API response. This narrows the issue to artifacts, processing or serving rather than guessing about model quality.

## K. Five-minute demonstration

1. **Introduce the task, 30 seconds:** use question 1.
2. **Show retrieval, 60 seconds:** search “the king and his sons,” inspect Sanskrit, translation attribution and an original-source link.
3. **Explain the experiment, 60 seconds:** open Experiments, state the shared candidate pool, and discuss base/projection/encoder results.
4. **Show multilingual handling, 45 seconds:** select IAST and explain explicit conversion; inspect a matched window when present.
5. **Show conceptual search, 60 seconds:** choose English concepts and query “How can an appetite for possessions keep growing even after a person becomes rich?” Explain the English-metadata path and separate metrics.
6. **Close, 45 seconds:** mention the multi-seed study, one remaining research question, and where the code verifies saved results.

Optional generation may take longer than the demo slot. Explain its architecture and show saved source-linked evidence if timing is tight.

Before the interview, start the backend and frontend using the root README. Test the specific queries you intend to demonstrate. If you plan to use explanation generation, check the installed Ollama model and configuration first.

## L. Files to open during a technical discussion

| Discussion | File |
|---|---|
| Data cleaning and split policy | [embedding_assignment.py](../backend/app/embedding_assignment.py) |
| Trainable block and loss | [encoder_training.py](../backend/app/encoder_training.py) |
| Full training loop and checkpoint selection | [train_encoder.py](../scripts/train_encoder.py) |
| Metric definitions | [evaluation.py](../backend/app/evaluation.py) |
| Windowing and normalization | [multilingual.py](../backend/app/multilingual.py) |
| Fusion and translation index | [semantic_search.py](../backend/app/semantic_search.py) |
| API retrieval and evidence gate | [option2_demo.py](../backend/app/option2_demo.py) |
| Generator adapters | [generation.py](../backend/app/generation.py) |
| Main measured results | [encoder report](../research/option2-encoder/report.md) |
| Larger-data and hard-negative comparison | [study report](../research/option2-study/report.md) |
| IAST and long-text findings | [multilingual report](../research/multilingual/report.md) |
| Conceptual-question findings | [semantic report](../research/semantic/report.md) |

## Final rehearsal

Try answering these without reading: What changed during training? Why symmetric contrastive loss? What is the difference between a query and a candidate? Why did projection win? What does 100% IAST lookup mean? Why did translation-assisted search improve? Why is a valid citation not enough to prove faithfulness?

For each answer, point to one source file or one result artifact. That turns a memorized explanation into a technical discussion you can defend.

# Backend files

All paths below are relative to the repository root.

## backend/app/main.py

**Purpose:** FastAPI entry point and HTTP contract. `create_app()` constructs the application and separate demo services for the main checkpoint and optional study.

| Endpoint | Behavior |
|---|---|
| GET /api/health | Service status, configuration and checkpoint indicator. |
| GET /api/option2/summary | Main training configuration, saved metrics and selected failure examples. |
| POST /api/option2/search | Query the main checkpoint. |
| POST /api/option2/answer | Retrieve evidence and request an optional explanation. |
| GET /api/option2/study | Nine-run optional-study summaries and aggregates. |
| POST /api/option2/study/search | Query the study checkpoint. |
| GET /api/option2/semantic | Saved conceptual-search results, authorship and split counts. |

Summary routes read JSON; search routes load model artifacts through the service. Missing artifacts produce useful unavailable responses. Middleware checks browser origins and declared request size. Exception handlers avoid returning internal stack traces.

**Connection:** frontend request -> schema validation -> service -> JSON response. A successful health response alone does not prove every model/index file is usable.

## backend/app/config.py

**Purpose:** central configuration. Finds the repository root, loads the root `.env`, and reads `CROSSLINGUAL_*` variables.

**Key values:** `DATA`, `STORAGE`, `ASSIGNMENT_RUN`, `MODEL`, `REVISION`, and application `VERSION`. The default active run is `storage/option2-encoder-v2`.

**Why it exists:** scripts and API services share paths and model settings. Secrets remain on the backend. `required_setting()` raises a clear error for a missing required option.

## backend/app/schemas.py

**Purpose:** validate incoming search data with Pydantic.

- `QueryRequest`: trims the query, rejects blank/NUL-containing text, limits length to 4,000 characters and result count to 1-30.
- `AssignmentSearchRequest`: adds `input_script` and `passage_mode`.
- `script_consistency()`: rejects Devanagari in explicit IAST mode and rejects Sanskrit-script input for English translation-assisted mode.

**Input/output:** untrusted request JSON becomes a validated Python object. Invalid requests are rejected before model work.

## backend/app/embedding_assignment.py

**Purpose:** aligned data preparation and the pilot vector evaluator.

- `clean()`: NFC Unicode and whitespace normalization.
- `load_rows()`: reads JSONL into records.
- `prepare()`: aligns .sn/.en lines; validates equal lengths; removes empty/exact-duplicate records; preserves upstream splits; samples deterministically.
- `evaluate_vectors()`: builds FAISS `IndexFlatIP`, retrieves up to ten IDs and averages per-query metrics.

Test records receive duplicate-removal priority over development and training records. IDs retain the source split and one-based line number. Normalized prepared records are separate from raw downloaded bytes.

The evaluator assumes query/document vector order follows the same aligned records. It expects normalized vectors when interpreting inner product as cosine similarity.

## backend/app/encoder_training.py

**Purpose:** reusable PyTorch learning primitives.

`unfreeze_last_block()` freezes every parameter, then enables gradients for the final encoder layer. It assumes the current encoder exposes `model[0].auto_model.encoder.layer`.

`contrastive_loss()` normalizes both batches, computes pairwise cosine similarities divided by temperature, and averages cross-entropy in both directions. It rejects invalid shapes, batches smaller than two and nonpositive temperature.

**Connection:** `train_encoder.py` handles epochs and saving; this module defines which weights learn and how the loss is calculated.

## backend/app/research_extensions.py

**Purpose:** optional projection experiments.

`mine_negatives()` selects similar nonpositive training passages. It excludes self matches and near duplicates using English/Sanskrit similarity thresholds. It raises an error if no eligible negative exists.

`projection_loss()` adds mined negatives to the forward objective, masks negatives already represented in the positive batch, and retains the reverse in-batch objective.

`summarize_seeds()` returns each metric's mean and sample standard deviation using `ddof=1`. Three seeds estimate variability; their standard deviation is not a confidence interval.

## backend/app/evaluation.py

**Purpose:** one shared metric implementation for retrieval experiments.

`metrics(retrieved, relevant)` accepts ranked passage IDs and positive relevance grades. Duplicate retrieved IDs are removed while preserving order.

- Recall@5/10: relevant passages retrieved within the cutoff divided by all judged relevant passages.
- MRR@10: reciprocal rank of the first relevant hit, or zero.
- nDCG@10: discounted graded gain divided by ideal discounted gain. Gain is `2^grade - 1`.
- With no positive judgments, returns `None` so a caller can exclude the query explicitly.

Example: relevant IDs A and B, retrieved order X, A, B. Recall@5 = 1 and MRR@10 = 1/2.

## backend/app/nlp.py

**Purpose:** conservative lexical normalization and tokenization.

`normalize()` converts Devanagari to IAST when present, applies NFC, lowercase and whitespace normalization. `tokens()` extracts Unicode word sequences. `devanagari()` uses the transliteration library for IAST conversion.

This is lexical preprocessing. It does not perform morphological parsing, sandhi splitting or translation. Dense query normalization is handled separately in `multilingual.py`.

## backend/app/multilingual.py

**Purpose:** script handling and source-preserving long-text retrieval.

- `normalize_query()`: retains English/Devanagari in auto mode; converts explicitly selected IAST to Devanagari.
- `token_windows()`: creates overlapping windows, default 128 tokens with 24-token overlap. It accounts for special tokens and checks each substring's final token length.
- Each window records original character offsets, exact text and token count.
- `passage_ranking()`: computes similarities across query/document windows, keeps each passage's best match and returns unique passages with their matched excerpt.
- `fingerprint()`: hashes model files, source document records and original vectors to detect stale derived indexes.

Matching long-passage tails improves coverage. A matching tail alone does not prove conceptual understanding.

## backend/app/semantic_search.py

**Purpose:** search attributed English translations and map hits back to Sanskrit.

`lexical_tokens()` tokenizes English metadata. `fuse()` implements weighted reciprocal rank fusion: each passage receives `weight / (k + rank)` from a ranking. Default k is 60; rankings, rather than incompatible raw scores, are combined.

`validate_questions()` checks question IDs, allowed splits, known passage IDs and integer grades 0-2.

`TranslationIndex` validates the index version, model/document fingerprint and file checksums. It loads translation windows/vectors and builds English BM25. `rankings()` returns dense and lexical ranked IDs.

**Connection:** `semantic_benchmark.py` builds artifacts and selects a configuration; `AssignmentDemo` consumes them.

## backend/app/option2_demo.py

**Purpose:** serving layer used by the web API.

`AssignmentDemo` lazily loads the checkpoint and vectors; a lock protects shared loading/search state. `search()` dispatches among original, window and bilingual retrieval. It returns real record IDs, full source text, translations, source URLs and processing metadata.

In bilingual mode it obtains Sanskrit, translation-dense and translation-lexical candidate rankings, then uses saved selection weights. Component ranks explain how each candidate contributed.

`answer()` retrieves first. Its evidence filter requires at least two overlapping non-stopword tokens and selects at most three passages. It validates provider JSON and citations. Responses distinguish `disabled`, `abstained`, `generated`, and `unavailable`.

This heuristic may reject paraphrases with little lexical overlap; it is not a calibrated probability of answerability.

## backend/app/generation.py

**Purpose:** provider-independent optional answer generation.

- `Provider`: interface with a `generate(query, passages)` method.
- `GroundedOutput`: strict schema for interpretation, citation IDs and abstention.
- `OllamaProvider`: validates a loopback HTTP URL, checks the model is installed, then calls Ollama /api/chat with a JSON schema.
- `CompatibleProvider`: sends the query/evidence to a configured compatible hosted endpoint using backend credentials.
- `configured_provider()`: selects the adapter from configuration.

The Ollama adapter uses temperature 0 and a bounded output/context setting. It does not download or train models. Mistral produces optional explanations; the embedding model handles retrieval.

## backend/app/artifacts.py

**Purpose:** portable JSON exports. `export_json()` walks nested data and converts strings beginning with the workspace path into project-relative paths. Numeric metrics are preserved and an export note is added.

## backend/app/errors.py

**Purpose:** defines `RetrievalUnavailable`, allowing missing/stale retrieval artifacts to become a controlled API error rather than an internal traceback.

## backend/app/__init__.py

**Purpose:** marks the directory as the importable Python `app` package. It carries no training or request workflow.

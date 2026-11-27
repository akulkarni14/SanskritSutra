# Tests and explaining the project

## Backend test files

| File under backend/tests/ | What it checks |
|---|---|
| test_assignment_contract.py | Active API routes, query boundaries, metric edge cases and portable exports. |
| test_encoder_training.py | Contrastive gradients, invalid batches and only the final block being trainable. |
| test_local_generation.py | Mocked Ollama payload, local URL restrictions, citation validation, abstention and provider failure. |
| test_multilingual.py | Unicode/IAST handling, script validation, token-window budgets, source coverage and passage aggregation. |
| test_notebook_support.py | Project discovery, missing/partial checkpoint handling, versioned semantic paths and setup syntax. |
| test_option2.py | Unicode cleaning, deterministic splits, alignment errors, FAISS metrics, split separation and summary behavior. |
| test_research_extensions.py | Negative mining, duplicate masking, gradients and sample standard deviation. |
| test_semantic_search.py | Weighted fusion, judgment validation, English-only mode, missing indexes, fixed splits and saved summary values. |

Tests use small fixtures for isolated behavior. Real checkpoint reload and full-ranking checks live in the verification scripts described in the scripts guide.

## Frontend and browser test files

| File | What it checks |
|---|---|
| apps/web/tests/setup.ts | Shared testing-library environment setup. |
| apps/web/tests/assignment.test.tsx | Navigation, theme persistence, search/explanation rendering, errors, processing options, saved metrics and provenance. |
| apps/web/tests/study.test.tsx | Missing study, retry behavior, study statistics and checkpoint availability. |
| apps/web/tests/semantic.test.tsx | Empty/error states and rendering returned conceptual metrics with annotation context. |
| apps/web/e2e/assignment.spec.ts | Real browser/API interaction: retrieval, IAST, conceptual search, study search, metrics, navigation, responsive layouts and themes. |

Unit-test fetch/provider mocks avoid model calls. Playwright uses the running services and prepared checkpoint. These tests assess behavior and consistency; a passing test does not prove broad retrieval accuracy.

## Understanding the learning objective

For a batch of aligned English/Sanskrit embeddings Q and D:

```text
S = normalize(Q) @ normalize(D).T / temperature
labels = [0, 1, ..., batch_size - 1]
loss = (cross_entropy(S, labels) + cross_entropy(S.T, labels)) / 2
```

The correct pairs are on the similarity matrix diagonal. Other entries act as competitors. Lower loss means the correct pairs are easier to distinguish within the batch. Validation retrieval metrics determine which checkpoint is retained.

## Explaining the metrics with a small example

Assume relevant IDs are A and B; returned order starts X, A, Y, B.

- Recall@5 is 2/2 = 1 because both relevant passages appear.
- MRR@10 is 1/2 = 0.5 because the first relevant passage is second.
- nDCG also considers the relevance grade and discounts lower positions.
- A query with no positive labels has no defined recall in this implementation and is excluded.

These are example calculations, not experimental results.

## Answers you can use in an interview

**What did you train?**

I trained a shared projection baseline and fine-tuned the final block of a multilingual MiniLM encoder using aligned Sanskrit-English pairs. I selected checkpoints using validation MRR@10 and compared their retrieval rankings.

**What does the projection do?**

It applies a learned 384-by-384 matrix to an existing embedding and renormalizes the result. The same transformation is used for both languages, so training can improve their relative alignment without updating the base encoder.

**Why did projection perform better in the recorded comparison?**

The observed result favors projection on that test set. A small trainable matrix is a plausible fit for limited data and preserves pretrained features. Encoder adaptation changes more parameters and may need different data or hyperparameters. The experiment does not isolate a single causal explanation.

**What exactly was Mistral used for?**

An optional explanation after retrieval. The project passes selected passages and validates returned citation IDs. Mistral was not fine-tuned by the embedding-training scripts.

**How did you handle long passages?**

I built overlapping token windows that respect the encoder's token budget and retain character offsets. Each passage is ranked by its best matching window, allowing text beyond the first model window to participate.

**How did you improve English conceptual search?**

I indexed the existing attributed English translations, selected a ranking policy using development questions, and returned the linked Sanskrit records. That changes the search pipeline and searchable evidence; it does not add encoder training.

**How did you reduce evaluation leakage?**

Preparation removes exact duplicates across splits. Main test queries exclude previously inspected pilot query IDs. Checkpoints and semantic configurations are selected on development metrics. The conceptual benchmark keeps explicit question splits and frozen judgments.

**What does source grounding guarantee here?**

The returned source ID links to an actual indexed record. Generator citation IDs are checked against supplied evidence. Human interpretation of semantic support remains necessary; identifier validity alone is narrower than answer faithfulness.

**How do you show the code and results agree?**

The verification scripts reload checkpoints, regenerate sample vectors, recompute rankings/metrics and compare API responses with saved results. Packaging checks validate checksums and run tests from an extracted source ZIP.

## Suggested code-reading exercise

Start in App.tsx's search handler, follow api.ts into main.py, then inspect AssignmentDemo.search(), normalize_query() and passage_ranking(). Return to PassageCard to see how the source metadata becomes visible.

For training, start with train_encoder.py, follow unfreeze_last_block() and contrastive_loss(), then inspect evaluation.metrics() and the exported main results.json.

## Documentation verification for this folder

This is a code explanation, not a new training experiment. Its source paths and Markdown links are checked against the workspace. Creating it changes no model weights, benchmark results or submitted archive.

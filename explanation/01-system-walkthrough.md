# How the system works

## The task

The project trains multilingual embeddings for English-to-Sanskrit retrieval. Given an English query, it ranks Sanskrit passages and displays their attributed English translations and original dataset records.

The primary benchmark uses English translations as queries. A separate conceptual-question benchmark asks independently phrased questions with provisional relevance labels.

## Training and data flow

```mermaid
flowchart TD
    A[download_itihasa.py: pinned source files] --> B[embedding_assignment.py: clean and split]
    B --> C[option2.py: train projection baseline]
    B --> D[train_encoder.py: fine-tune last encoder block]
    C --> D
    D --> E[Saved model and document vectors]
    E --> F[evaluate_multilingual.py: Sanskrit windows]
    E --> G[semantic_benchmark.py: English translation windows]
    F --> H[Search API]
    G --> H
    H --> I[React interface]
```

1. The downloader retrieves aligned Sanskrit and English lines from a pinned source revision.
2. Preparation checks alignment, normalizes Unicode/whitespace, removes exact duplicates and creates reproducible splits.
3. Projection training learns a small shared matrix over fixed embeddings.
4. Encoder training updates the final transformer block. It uses the same training/development pairs as the projection comparator.
5. Validation MRR@10 selects the saved checkpoint.
6. Evaluation compares methods on the chosen candidate pool. It exports actual rankings and scores.
7. Index-building scripts encode complete source passages as overlapping windows for the demo.

## What changes during training?

| Experiment | Trainable part | Fixed part |
|---|---|---|
| Projection baseline | Shared 384 x 384 linear matrix | Pretrained encoder |
| Main encoder experiment | Last MiniLM transformer block | Earlier encoder layers |
| Optional three-seed study | Shared projection with different data sizes/negatives | Pretrained encoder |
| Translation-assisted search | Retrieval configuration selected using development scores | Existing encoder weights |
| Optional Mistral explanation | No training in this project | Installed generator weights |

The projection has 147,456 weights: 384 multiplied by 384, without a bias. Encoder training changes representations inside the transformer. Both are learning experiments, but they adapt different parts of the computation.

## A search request, step by step

1. In `App.tsx`, the user enters a query and selects input format and passage handling.
2. `api.ts` sends JSON to `POST /api/option2/search`.
3. `schemas.py` validates length, script and mode.
4. `main.py` forwards the request to `AssignmentDemo.search()`.
5. `normalize_query()` normalizes whitespace/Unicode and converts explicitly selected IAST input.
6. The saved encoder converts the query to a normalized vector, or several vectors for long input.
7. The selected retrieval path ranks passages.
8. The API attaches Sanskrit, translation, score, stable ID and source URL.
9. `PassageCard` displays the result and source link.

### Three passage modes

- `original`: use the original 128-token model setting and stored document vectors, searched with FAISS.
- `chunked`: encode overlapping query windows and compare them with Sanskrit document windows. Keep the best window score for each passage.
- `bilingual`: use existing English translations as searchable metadata, combine configured rankings, and return the linked Sanskrit records.

The frontend starts with `chunked`. The API schema defaults to `original` when a client omits the mode. This distinction matters when reproducing the original benchmark.

Window retrieval uses NumPy matrix operations; the original vector search uses FAISS. A persisted FAISS index file is not required: the original index is constructed from saved vectors when the service loads.

## Optional explanation flow

The Explain button calls `/api/option2/answer`. The backend retrieves again, applies a lexical evidence filter, and supplies up to three selected passages to the configured provider. Returned citation IDs must belong to those supplied passages.

The generator can return an interpretation, abstain, be disabled, or be unavailable. Search remains usable without a generator. Citation membership validates the identifiers; it does not establish that every sentence is supported.

## Where scores come from

The dashboard loads saved experiment JSON through the API. It does not retrain a model when a page opens. The original encoder, optional study and conceptual evaluation have different protocols, so compare methods within a given experiment.

## A concrete training example

Suppose a batch contains three English/Sanskrit aligned pairs. The model makes a 3 x 3 similarity matrix. The diagonal cells represent correct pairings. Contrastive loss encourages larger diagonal scores relative to the competing cells. It applies this objective in both English-to-Sanskrit and Sanskrit-to-English directions.

At inference time there is no loss calculation or gradient update. The model only encodes text and the retriever ranks candidates.

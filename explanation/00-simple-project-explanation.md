# Crosslingual Sanskrit Retrieval Project

## What is this project?

This project helps a user find Sanskrit passages by typing English or Sanskrit text.

For example, a user can type:

> the king and his sons

The system converts the query into numbers, compares those numbers with Sanskrit passages, and shows the passages that look most relevant.

The project was created for **AI/ML Assignment Option 2: multilingual embedding training for Sanskrit and English retrieval**.

## The main idea

Computers do not directly understand the meaning of a sentence. The project converts text into a list of numbers called an **embedding**.

Texts with similar meaning should have similar embeddings. The project tries to place related English and Sanskrit passages close to each other in this number space.

The system then searches for the closest Sanskrit passages.

## What data was used?

The project uses the Itihasa dataset.

It contains:

- Sanskrit passages from the Ramayana and Mahabharata.
- English translations connected to those passages.
- Training, development and test splits.

Each English passage and Sanskrit passage form an aligned pair. The English passage is used as the query, and its connected Sanskrit passage is treated as the correct result.

The project keeps the original source information, line number and licence details. A source line is a dataset reference; it is not automatically a canonical verse number.

## What happens to the data?

The data preparation code:

1. Reads the Sanskrit and English files.
2. Checks that both files have the same number of lines.
3. Normalizes Unicode and extra spaces.
4. Removes empty records.
5. Removes exact duplicate records.
6. Keeps the original split and source line.
7. Creates JSONL files with stable IDs.

The original downloaded files are kept separate from the cleaned experiment files.

## What model was used?

The project starts with:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

This is a multilingual text model. It creates a 384-number embedding for each input.

The model uses a transformer to read the text and mean pooling to create one vector for the complete input.

## What was trained?

There are two important training experiments.

### 1. Projection training

The original encoder is kept fixed. A new 384 by 384 matrix is added after the encoder.

This matrix learns how to move the existing embeddings so that English and Sanskrit pairs become easier to match.

This is a small and efficient training method.

### 2. Last-block encoder fine-tuning

The final transformer block is trained. Earlier transformer blocks stay frozen.

This allows the model to adapt more deeply than projection training, while using less compute than training the whole model.

The main assignment experiment trained:

- 1,024 training pairs.
- 128 development pairs.
- Three epochs.
- Batch size 16.
- AdamW optimizer.
- Learning rate 0.00002.
- Temperature 0.05.

The model was trained with a symmetric contrastive loss.

## What is contrastive learning?

For a small group of English and Sanskrit pairs, the correct pair is placed on the diagonal of a similarity table.

The model is rewarded when:

- English passage 1 is closest to Sanskrit passage 1.
- English passage 2 is closest to Sanskrit passage 2.
- The other passages are treated as competitors.

The loss works in both directions:

- English to Sanskrit.
- Sanskrit to English.

This teaches the model to bring matching pairs closer together.

## How is retrieval performed?

At search time:

1. The user enters a query.
2. The backend validates the query.
3. The model converts the query into an embedding.
4. Stored Sanskrit embeddings are compared with the query embedding.
5. The highest-scoring passages are returned.
6. The interface shows the Sanskrit, English translation and source link.

The vectors are normalized, so the dot product represents cosine similarity.

The project also includes BM25 lexical search and a hybrid method using reciprocal rank fusion.

## How were long passages handled?

Embedding models have a token limit. A long passage may be too large to fit at once.

The project splits long text into overlapping windows. Each window remembers its exact character position in the original passage.

The system searches the windows and keeps the best score for each original passage.

This allows the user to inspect the exact matching part of a long passage.

## How was IAST handled?

Sanskrit can be written in Devanagari or IAST Roman letters.

The user can explicitly choose IAST mode. The project uses a transliteration library to convert IAST into Devanagari before searching.

The original query is kept visible, and the normalized search form is shown separately.

This avoids treating Roman Sanskrit as ordinary English by mistake.

## What were the main results?

The main comparison used 512 queries against 11,694 Sanskrit candidates.

The main Recall@10 results were:

| Method | Recall@10 |
|---|---:|
| BM25 | 0.015625 |
| Pretrained embeddings | 0.058594 |
| Projection training | 0.099609 |
| Last-block fine-tuning | 0.082031 |
| Fine-tuned hybrid | 0.087891 |

The fine-tuned encoder improved over the original pretrained model. The projection method performed best in this recorded comparison.

This result does not prove that projection training is always better. It is the result of this dataset, configuration and test set.

## What do the evaluation metrics mean?

- **Recall@5:** Was the correct passage in the first five results?
- **Recall@10:** Was the correct passage in the first ten results?
- **MRR@10:** How high was the first correct result?
- **nDCG@10:** How good was the ranking when relevance levels are considered?

The metrics measure retrieval. They do not measure whether an AI-generated explanation is completely correct.

## What is the semantic search experiment?

The project also tests questions written in a more natural way, such as questions about an idea rather than a copied translation.

For these queries, the system can search the English translations already connected to the Sanskrit records, then return the linked Sanskrit passages.

This is called translation-assisted retrieval.

It improves the search pipeline for English questions. It does not mean that the Sanskrit encoder itself learned every possible meaning.

## What is the optional RAG feature?

RAG means **retrieval-augmented generation**.

The project retrieves passages first. If a local model is enabled, it receives only a small set of retrieved passages and the user's question.

The model may produce a short interpretation and citation IDs.

The backend checks that every citation ID belongs to the retrieved passages.

The local Mistral model was not fine-tuned. It is used only after retrieval to explain the evidence.

If evidence is weak, generation can be disabled or the system can abstain.

## What is the website?

The website is the user interface for the project.

It is built with React, TypeScript and Vite.

It includes:

- Retrieval search.
- Sanskrit and English result display.
- Source links.
- Experiment metrics.
- Dataset and licence information.
- Methodology explanation.
- Optional study results.
- Light and dark themes.

The website communicates with the Python FastAPI backend.

The browser does not contain model-provider secrets.

## What is the backend?

The backend is written in Python with FastAPI.

It provides endpoints for:

- Checking service health.
- Reading experiment summaries.
- Searching passages.
- Requesting optional explanations.
- Reading conceptual-search results.
- Searching the optional study checkpoint.

The backend loads the saved model and retrieval files. It does not retrain the model when the website opens.

## What are the notebooks?

There are two notebooks:

1. `option2_encoder_colab.ipynb`
   - Main workflow.
   - Finds the extracted project.
   - Installs missing dependencies.
   - Downloads and prepares data when needed.
   - Runs training and evaluation scripts.
   - Shows results and source-linked examples.

2. `option2_encoder_local_executed.ipynb`
   - Same workflow.
   - Contains saved execution output for review.

The notebook calls the project scripts instead of copying the training code into every cell.

## What are the reports and sample outputs?

Reports explain the method, results and limitations in Markdown files under `research/`.

Sample JSON files show real API responses and source-linked results.

Verification JSON files record checks such as:

- Checkpoint reload.
- Vector reproduction.
- Metric reproduction.
- API ranking agreement.

## Why are model weights not inside the ZIP?

The trained model files are large. The submission ZIP contains the code, data metadata, reports, sample outputs, notebooks and checkpoint hashes.

The README explains where the local checkpoints are stored and how to recreate them with the training scripts.

## How is the ZIP checked?

The packaging script selects the required source files and writes a manifest of SHA-256 hashes.

The smoke test extracts the ZIP into a temporary folder and checks:

- ZIP integrity.
- File hashes.
- Safe extraction paths.
- Notebook startup.
- Backend tests.
- API startup without model weights.

## Simple final explanation

“This project trains and evaluates a multilingual embedding model for English-to-Sanskrit retrieval. It uses aligned Sanskrit and English passages, contrastive learning, normalized vector search and evaluation metrics such as Recall@10 and MRR@10. I compared a projection layer with last-block encoder fine-tuning. The projection performed better in the recorded experiment, while last-block fine-tuning still improved over the original model. I built a FastAPI backend and React frontend so the results can be searched, inspected and traced to source records. Optional local Mistral generation happens only after retrieval and was not fine-tuned.”

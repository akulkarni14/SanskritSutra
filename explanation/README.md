# Crosslingual: file-by-file explanation

This folder explains the Option 2 assignment implementation. Read it alongside the source code: each guide names the file responsible for the behavior.

## Reading order

1. [Simple project explanation](00-simple-project-explanation.md): understand the submission in very simple words.
2. [System walkthrough](01-system-walkthrough.md): follow data, training and a search request.
3. [Backend files](02-backend-files.md): API, models, retrieval and generation.
4. [Scripts](03-script-files.md): commands that prepare, train, evaluate and package.
5. [Frontend files](04-frontend-files.md): pages, components, state and API calls.
6. [Data and saved artifacts](05-data-and-artifacts.md): what each data/result file means.
7. [Notebooks, configuration and documentation](06-notebooks-and-configuration.md): setup and supporting files.
8. [Tests and interview explanations](07-tests-and-interview.md): what is checked and how to explain the decisions.
9. [Detailed interview Q&A](08-detailed-interview-qa.md): 87 questions, technical follow-ups, coding exercises and a five-minute demonstration.

## Scope

The guides cover active application source, scripts, tests, configuration, notebooks, prepared data and research outputs. Repeated data files are explained by their exact filename and directory. Installed packages, caches and generated build bundles are dependencies or outputs rather than application components.

These guides were added after submission. The submitted ZIP is preserved; creating this folder does not rebuild it. The current packaging allowlist also does not include this folder.

## Useful vocabulary

| Term | Meaning in this project |
|---|---|
| Embedding | A vector of 384 numbers representing a passage or query. |
| Encoder | The MiniLM-based model that converts text into embeddings. |
| Projection | A trainable matrix that transforms an existing embedding. |
| Positive pair | An English translation and its aligned Sanskrit passage. |
| Negative | A competing passage used in the training objective. |
| Checkpoint | Saved model weights and configuration that can be loaded again. |
| Inference | Running an already trained model to encode text or generate output. |
| Validation/dev split | Data used to select a checkpoint or retrieval configuration. |
| Test split | Data used to measure the selected approach. |
| Manifest | Metadata describing files, versions, counts and checksums. |
| Fingerprint | A hash used to identify a particular model and document collection. |
| RAG | Retrieval followed by optional generation using the retrieved evidence. |
| IAST | A convention for writing Sanskrit in Roman letters with diacritics. |

# Data and saved files

## Source records

| File | Explanation |
|---|---|
| data/manifests/itihasa.json | Pinned source revision, original URLs, attribution, licence basis and file checksums. |
| data/raw/itihasa/train.sn | Sanskrit training lines from the source dataset. |
| data/raw/itihasa/train.en | English lines aligned by position with train.sn. |
| data/raw/itihasa/dev.sn and dev.en | Source development pair files. |
| data/raw/itihasa/test.sn and test.en | Source test pair files. |
| data/raw/itihasa/README.md | Upstream dataset description. |
| data/raw/itihasa/licence-card.md | Saved author dataset-card licence declaration. |
| data/raw/itihasa/LICENSE-2.0.txt | Apache licence text retained with the data evidence. |

Itihasa contains aligned Sanskrit/English material from the Ramayana and Mahabharata. IDs such as itihasa-test-123 refer to a dataset split and line. They are not canonical verse numbers.

## Prepared datasets

Each of `data/option2/`, `data/option2-encoder/`, and `data/option2-study/` contains:

| Filename | Meaning |
|---|---|
| train.jsonl | Pairs used for gradient training. One JSON record per line. |
| dev.jsonl | Pairs used to choose checkpoints. |
| test.jsonl | Prepared candidate records used for evaluation. Query subsets are recorded separately. |
| manifest.json | Split sizes, seed, normalization policy, duplicate audit and checksums. |

The pilot uses 1,024 training, 128 development and 256 test records. The main encoder dataset keeps the same training/development pairs and expands the test candidate pool to 11,694 records; 512 selected English queries are scored. The study uses up to 4,096 training pairs, 512 development pairs and its own 512 query IDs.

A prepared record holds `id`, `sanskrit`, `english`, `source_split`, `source_line`, and `review_status`. Source-line provenance enables the UI to construct original-record links.

## Conceptual questions

- `data/semantic/questions.json`: 20 AI-authored questions, split into six development, twelve test and two unsupported diagnostics. Includes authorship and protocol information.
- `data/semantic/judgments.json`: provisional relevance grades and supporting annotation information keyed by question/passage ID.

These files supply evaluation labels, not gradient-training pairs. A graded label of 2 gives greater nDCG gain than a label of 1. Unsupported questions are excluded from relevance metrics requiring positive labels.

## Runtime artifacts under storage

Run directories include `storage/option2-run`, `storage/option2-encoder-v2` and `storage/option2-study`. Files vary by run; the main encoder has:

| File | Purpose |
|---|---|
| model/ | Saved SentenceTransformers modules, tokenizer/configuration and weight files. |
| documents.json | Candidate records in vector-row order. |
| documents.npy | Numeric original-mode document embeddings. |
| results.json | Training settings, history and evaluated rankings/metrics. |
| protocol.json | Query IDs and experimental choices recorded before scoring. |
| training-progress.json | Epoch losses and development metrics. |
| chunks.json | Sanskrit window text, parent passage IDs and source offsets. |
| chunk-vectors.npy | One vector per Sanskrit window. |
| chunk-manifest.json | Version/fingerprint and index metadata. |
| translation-chunks.json | English translation windows linked to Sanskrit IDs. |
| translation-vectors.npy | One vector per English window. |
| translation-manifest.json | Translation index version, fingerprint and file hashes. |
| semantic-selection.json | Saved development-selected ranking weights/configuration. |

JSON is human-readable metadata. NPY stores numeric arrays efficiently. Safetensors/bin files inside model/ store learned parameters. Documents and vectors must stay in matching order.

Weights and runtime indexes are excluded from the source ZIP. Training/index commands regenerate them. Reading a research report does not reconstruct a checkpoint.

## Research exports

### research/option2/

`results.json`, `report.md` and `sample-output.json` describe the projection pilot. `licence-card.md` and `LICENSE-2.0.txt` retain redistribution evidence. Pilot scores use a smaller candidate pool than the final comparison.

### research/option2-encoder/

- `results.json`: complete main comparison and training metadata.
- `report.md`: readable design, results, interpretation and error analysis.
- `protocol.json`: fixed main query set and experimental configuration.
- `sample-output.json`: source-linked API response.
- `verification.json`: reload, vector and metric verification record.
- `checkpoint-manifest.json`: hashes of model files; hashes identify weights but do not contain them.
- `error-analysis.json`: selected failed queries with expected and retrieved records.

### research/option2-study/

- `results.json`: nine runs, histories and aggregates.
- `report.md`: study design and measured comparisons.
- `protocol.json`: data sizes, seeds, arms and query IDs.
- `selection.json`: selected study model information.
- `mined-negatives.json`: selected training negative IDs.
- `paired-differences.json`: method differences paired by seed.
- `sample-output.json`: selected-checkpoint search response.
- `verification.json`: reproduced vectors/metrics/API checks.
- `verification-environment.json`: Python, platform and library versions.

### research/multilingual/

- `protocol.json`: script/window diagnostic setup.
- `option2-encoder-v2.json` and `option2-study.json`: per-model diagnostic records.
- `results.json`: combined exported diagnostic results.
- `option2-encoder-v2-sample.json` and `option2-study-sample.json`: example source-window responses.
- `verification.json`: checks on window/source/index behavior.
- `report.md`: interpretation of the measured diagnostics.

### research/semantic/ and research/semantic-runtime/

Both use the following structure. The first is the recorded conceptual-search experiment; the second holds reproduced runtime evaluation. Checkpoint-dependent versions may use a suffixed directory.

- `pool.json`: frozen questions' candidate rankings and passage pool.
- `selection.json`: development-selected policy and benchmark checksums.
- `results.json`: per-method metrics, question rankings and missed positives.
- `verification.json`: recomputation, API agreement and window/vector checks.
- `report.md`: readable comparison and failure analysis.

The dashboard reads research/semantic. A runtime reproduction does not automatically replace the displayed recorded experiment.

## Submission artifact

`dist/Anany_Kulkarni_AI_ML_Assignment_Option2.zip` is the packaged submission. Inside it, `SUBMISSION-MANIFEST.json` records file hashes. This explanation folder is a later study aid; the submitted archive has not been rebuilt for it.

Raw datasets, cached downloads, installed packages, screenshots and build outputs are not automatically included by the packaging allowlist.

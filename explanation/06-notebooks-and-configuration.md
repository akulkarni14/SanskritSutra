# Notebooks, configuration and existing documentation

## notebooks/option2_encoder_colab.ipynb

Main executable workflow. Its nine code cells cover:

1. Extract the named ZIP under /content/crosslingual when available.
2. Locate the project, install missing dependencies, set imports and select device.
3. Check/download source data and prepare the pilot split when needed.
4. Train or explicitly reuse the projection and encoder checkpoints.
5. Display measured metrics, history-related results and script diagnostics.
6. Reload/verify the encoder and print source-linked samples.
7. Build or reuse matching Sanskrit/English window indexes.
8. Reproduce conceptual evaluation, configure search and verify results.
9. Run a conceptual query and display linked evidence.

Cells are generated from `scripts/build_assignment_notebook.py`, `notebook_support.py` and `semantic_notebook_cells.py`. The notebook calls training/evaluation scripts instead of maintaining a second implementation.

## notebooks/option2_encoder_local_executed.ipynb

Companion with the same cell source and saved execution outputs. Use it to inspect metrics, printed samples and runtime messages. Execution counts identify the sequence in which cells ran. Reuse messages identify when completed training artifacts were loaded.

## Root README.md

Main setup and submission guide: file locations, installation, running the API/frontend, training commands, model details, measured comparisons and notebook usage.

## Root .env.example

Public configuration template. It describes storage paths, base model/revision and optional generation settings. Copying it to .env creates machine-specific settings.

Relevant variables:

| Variable | Controls |
|---|---|
| CROSSLINGUAL_STORAGE | Model/artifact storage directory. |
| CROSSLINGUAL_ASSIGNMENT_RUN | Main checkpoint/run used by the API. |
| CROSSLINGUAL_MODEL | Base embedding model identifier. |
| CROSSLINGUAL_MODEL_REVISION | Pinned base-model version. |
| CROSSLINGUAL_GENERATION_ENABLED | Whether optional explanations are enabled. |
| CROSSLINGUAL_LLM_PROVIDER | Ollama or compatible endpoint adapter. |
| CROSSLINGUAL_LLM_MODEL | Generator model name. |
| CROSSLINGUAL_LLM_URL / LLM_KEY | Hosted endpoint and credential when that adapter is selected. |
| CROSSLINGUAL_OLLAMA_URL | Loopback Ollama address. |
| CROSSLINGUAL_OLLAMA_NUM_GPU | Optional Ollama GPU-layer setting, including CPU fallback. |

Changing the generator model name does not change the retrieval encoder.

## Root .gitignore

Excludes private settings, model storage, dependencies and generated artifacts from version control as configured. The ZIP script uses its own explicit allowlist; .gitignore alone does not control ZIP contents.

## Root LICENSE

Licence for the project code. Dataset attribution/licensing is documented separately in its manifest and source notices.

## backend/pyproject.toml

Defines the installable Python package, supported Python version, core dependencies and optional dependency groups.

The dense group adds SentenceTransformers/FAISS; test adds pytest; notebook adds notebook execution libraries. Editable installation makes the backend app package importable from scripts and Uvicorn.

## backend/requirements-lock.txt

Records resolved versions for the tested dependency environment. The pyproject dependency ranges are a more portable installation entry point for other environments. The lockfile supports exact-version reproduction where compatible.

## Existing docs: which file answers which question?

| File | Purpose |
|---|---|
| docs/api.md | Endpoint request/response contract and usage. |
| docs/architecture.md | System boundaries and data flow. |
| docs/assignment-submission.md | Assignment deliverables, reproduction and demo guidance. |
| docs/assignment-validation.md | Recorded validation approach and checks. |
| docs/colab-troubleshooting.md | Extraction, imports, dependencies and checkpoint reuse. |
| docs/data_provenance.md | Data origins, licences, attribution and processing. |
| docs/frontend-option2.md | Assignment interface routes and integration. |
| docs/limitations.md | Boundaries of the data, experiments and interpretations. |
| docs/local-model.md | Ollama configuration and generation behavior. |
| docs/methodology.md | Training/retrieval/evaluation reasoning. |
| docs/option2-handoff.md | Engineering handoff for the assignment workflow. |
| docs/option2.md | Projection pilot methodology and reproduction. |
| docs/optional-improvements.md | Three-seed study commands and artifacts. |
| docs/security.md | Input, configuration and provider-related safeguards. |
| docs/semantic-search.md | Translation-assisted conceptual-search design and results. |

Use experiment-specific JSON for exact settings and numbers; these documents explain how to interpret them.

# Scripts: preparing, training and verifying

Run scripts from the repository root using the installed Python environment. Scripts orchestrate work; backend modules contain reusable implementations.

## scripts/download_itihasa.py

Downloads six aligned source files, the source README, licence declaration and Apache licence text. The GitHub revision and expected Git blob hashes are pinned. Existing source files are checked rather than assumed correct.

**Writes:** `data/raw/itihasa/*` and `data/manifests/itihasa.json`.
**Why:** records exactly which bytes and licence declaration the experiment used.

## scripts/option2.py

Contains the original projection workflow, including the `prepare` and `train` CLI commands. Reads prepared aligned pairs and verifies their checksums.

Training encodes texts with the pretrained model, creates an identity-initialized bias-free linear head, and optimizes that head with symmetric contrastive loss. The base representations stay fixed. Development MRR selects the projection. The exported SentenceTransformers pipeline includes the learned projection.

**Writes:** model, documents, vectors, results and report under the chosen output directory, normally `storage/option2-run`.
**Remember:** its pilot evaluation has a smaller candidate pool than the main encoder comparison.

## scripts/train_encoder.py

Runs the main fine-tuning experiment. Validates configuration and data hashes, checks identical train/dev data against the projection comparator, and excludes the pilot's already inspected query IDs.

It freezes all but the last transformer block, trains with AdamW, clips gradients, and saves the best development-MRR checkpoint. It measures a nonzero weight-change norm as evidence that encoder parameters changed.

It evaluates base, projected, trained, lexical and hybrid rankings on 512 queries against the cleaned test candidates. It records truncation diagnostics and surface-script probes.

**Inputs:** prepared encoder data, pretrained model and projection run.
**Writes:** checkpoint, protocol, progress, result JSON and serving vectors.
**Path detail:** the CLI's default output is `storage/option2-encoder`; the documented active run explicitly passes `--output storage/option2-encoder-v2`.

## scripts/run_optional_study.py

Runs three projection-training arms across seeds 42, 43 and 44: smaller in-batch training, larger in-batch training, and larger training with mined hard negatives. Encodes with a fixed base model and trains projections.

Uses fresh query IDs relative to prior runs. Records a protocol, histories, seed aggregates, mined negative IDs and a development-selected checkpoint.

**Outputs:** `data/option2-study`, `storage/option2-study` and exported `research/option2-study` artifacts.
**Interpretation:** more data and more optimizer steps both change; this is not an equal-compute experiment.

## scripts/evaluate_multilingual.py

Builds Sanskrit token-window indexes for the encoder and/or study run. Records windows, vectors and a fingerprint manifest. Without `--build-only`, it also runs script and long-passage diagnostics.

**Options:** `--models option2-encoder-v2`, `--models option2-study`, `--build-only`, and report output directory.
**Outputs:** `chunks.json`, `chunk-vectors.npy`, `chunk-manifest.json` in run directories; diagnostics under `research/multilingual`.

## scripts/semantic_benchmark.py

Coordinates the conceptual-query experiment through four stages:

| Stage | Action |
|---|---|
| build | Encode attributed English translation windows and save index metadata. |
| pool | Freeze candidate rankings and a finite pool of passages per question. |
| evaluate | Validate judgments, compare six configurations, select by development MRR, then score test questions. |
| configure | Restore a saved compatible selection for runtime search. |

The six configurations combine Sanskrit-dense, translation-dense and translation-BM25 rankings with different weights. Evaluation writes results, selection and a Markdown report. Completed evaluations require a new output directory for another run.

**Data:** `data/semantic/questions.json` and `judgments.json`.
**Runtime output:** `storage/option2-encoder-v2/semantic-selection.json`.
**Important:** this stage selects search policy; it does not update encoder weights.

## scripts/export_option2.py

Exports the pilot results using portable paths, copies its report and includes source licence evidence under `research/option2`. It does not train or rescore a model.

## scripts/finalize_assignment.py

Reloads the active encoder checkpoint, compares 32 regenerated document vectors with saved vectors, recomputes query metrics and checks API ranking agreement.

Exports `results.json`, `protocol.json`, `sample-output.json`, `verification.json`, `checkpoint-manifest.json`, `error-analysis.json` and the main report under `research/option2-encoder`.

**Why:** connects saved weights, exported numbers and actual serving behavior.

## scripts/finalize_optional_study.py

Reloads the selected study checkpoint, reproduces metrics and seed summaries, checks the study search API, then exports sample output, environment details, verification, paired seed differences and a report.

Paired differences compare runs with the same seed. These artifacts explain variability without asserting a significance test.

## scripts/finalize_multilingual.py

Checks window/index behavior and exports the multilingual report and verification artifacts. It documents the difference between script/tail lookup coverage and semantic retrieval.

## scripts/verify_option2.py

Verifies the original projection run: reloads the model, reproduces vectors and pilot metrics, checks API search, validates notebook structure and exports a pilot sample.

It explicitly selects `storage/option2-run`. Use `finalize_assignment.py` for the main active encoder verification.

## scripts/verify_semantic.py

Recomputes semantic metrics from saved rankings/judgments, checks their means and fingerprints, and compares real bilingual API results with saved selected-method results.

Also validates translation-window source offsets, token budgets and regenerated vector samples. Writes `verification.json` to the selected results directory.

## scripts/test_local_llm.py

An explicit live integration check that calls the configured generator through the real API. Checks a supported answer's citation membership and an unrelated query's abstention.

Requires the trained retrieval run and configured generation service. Ordinary unit tests mock provider calls; this script actually invokes the configured service.

## scripts/notebook_support.py

Shared notebook setup helpers:

- `find_project_root()`: locates extracted project files or respects an explicit override.
- `checkpoint_ready()`: checks required artifacts and actual weight files; incomplete runs get an error.
- `semantic_runtime_path()`: finds compatible or versioned runtime result folders based on checkpoint/data identity.
- `execution_environment()`: puts Jupyter runtime/cache files in the project.
- `setup_cell()`: constructs executable setup code for the notebook.
- `save_executed()`: exports execution outputs while replacing the absolute workspace prefix.

## scripts/build_assignment_notebook.py

Builds the main notebook from Python-defined cells, imports shared semantic cells, and validates notebook format. `--execute` runs it and writes the companion with saved outputs.

The notebook calls existing scripts, keeping training logic in one place. Changes to generated cells should also be made in this generator or the shared cell source.

## scripts/semantic_notebook_cells.py

Defines the notebook's semantic extension: validate/reuse indexes, build missing windows, select a compatible runtime result directory, reproduce evaluation, configure search and display source-linked results.

It reuses the trained encoder and fixed question/judgment files.

## scripts/validate_notebooks.py

Parses both notebooks with nbformat, syntax-checks code cells with Python AST, rejects saved error outputs and confirms their cell source matches. It requires execution counts in the saved-output companion.

This validates notebook structure and consistency; it does not rerun training.

## scripts/package_assignment.py

Builds the named submission ZIP using explicit allowed file patterns. Writes `SUBMISSION-MANIFEST.json` containing SHA-256 hashes. Checks ZIP integrity and excludes private settings, weights, installed dependencies and archived material.

It overwrites the output ZIP when run. Since submission is complete, the explanation-folder addition does not run this script.

## scripts/smoke_submission.py

Extracts the ZIP into a temporary workspace, checks hashes and path containment, runs the first notebook code cell, executes packaged backend tests and verifies API startup without model files.

Uses the installed Python dependencies. It tests the extracted project, which catches missing source files and packaging mistakes that workspace-only tests may miss.

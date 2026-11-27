# Crosslingual notebook setup and portability

Use `option2_encoder_colab.ipynb` to run the assignment workflow.
`option2_encoder_local_executed.ipynb` provides saved outputs for review.
Optional study commands are listed in `docs/optional-improvements.md`.

1. Upload and extract the source ZIP before running the notebook. A notebook alone
   does not include backend code, training scripts, or prepared datasets.
2. `/content/crosslingual` is a suggested folder, not a required hardcoded path.
   The first cell detects the repository from the working directory, its
   conventional notebooks/scripts parent, or a direct child of `/content`.
   Set `PROJECT_ROOT` explicitly for nested or ambiguous extractions.
3. The first cell adds this repository's backend to both the running kernel and
   subprocess import paths. Missing dependencies are installed with the running
   Python executable, avoiding reliance on a stale editable-install import hook.
4. All cached raw dataset files are validated. Missing files are downloaded;
   merely finding `train.sn` no longer skips missing dev/test files.
5. Complete checkpoints require model weights, modules, documents and results.
   Partial runs produce an actionable error and are preserved. Restore the full
   checkpoint or move the partial directory to a named backup before retrying;
   the notebook never deletes training work automatically.
6. Semantic results from another checkpoint are not reused. A checkpoint/data
   fingerprint chooses a versioned runtime directory while preserving bundled
   results. Repeated runs of the same checkpoint can reuse compatible results.
7. New encoder training can use CUDA, but final trained-encoder evaluation and
   canonical vectors are generated on CPU to match API/reload checks.

Run all cells in order. If modules from another project were already imported,
restart the kernel after setting the correct root. After upgrading an already
imported binary dependency, restart the runtime and rerun from the setup cell.
Optional progress-bar/widget warnings are not training errors; warnings are kept
in the executed notebooks. Only the absolute local workspace prefix is redacted
to `<project>` in exported outputs, with that transformation recorded in metadata.

Configuration uses `CROSSLINGUAL_*` variables. Private `.env` files are not bundled.

If a Colab cell fails, retain its traceback, Python version and cell number
when troubleshooting.

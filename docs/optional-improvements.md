# Optional improvements: implementation and reproduction

## Completed study

The study compares three projection-training arms with seeds 42, 43 and 44:

- 1,024 pairs with in-batch negatives.
- 4,096 pairs with in-batch negatives.
- 4,096 pairs with additional mined hard negatives.

All use the same 512 development pairs and 512 fresh test query IDs against
11,694 candidates. Previous pilot and encoder test queries are excluded. Dataset
sampling stays fixed; seeds vary training order. Each checkpoint and the model
available for study inference are selected by validation MRR before test scores
are calculated. All nine runs and their epoch histories remain available.

The original last-block encoder experiment is preserved. The optional experiment
trains a projection because that approach performed better previously; it does
not pretend to perform additional transformer training. Visit **Further study**
at `/study` to inspect the comparison and search its selected checkpoint.

The measured mean Recall@10 is 0.1113, 0.1445 and 0.1328 respectively. More pairs
helped in this experiment; hard negatives did not outperform the larger in-batch
arm. Do not compare these numbers directly with the previous report's different
query set. The new report also recomputes the original baselines on these queries.

## Commands

First complete the original dataset and baseline training commands in README.
Then, from the root with the backend installed:

```powershell
.\.venv\Scripts\python.exe scripts/run_optional_study.py
.\.venv\Scripts\python.exe scripts/finalize_optional_study.py
.\.venv\Scripts\python.exe scripts/evaluate_multilingual.py --build-only
.\.venv\Scripts\python.exe scripts/package_assignment.py
```

The training script refuses to overwrite an existing study. Its protocol is
written before training. It requires the locally cached base model and earlier
baseline result files; the main assignment notebook establishes those prerequisites.
The study uses CPU and the same dataset. Run the commands above after completing
the main notebook or its equivalent local training workflow.

The current web UI uses source-window retrieval by default. Rebuild its indexes
after training with the command above; they are generated artifacts excluded
from the source ZIP. The IAST/long-passage comparison has a separate fixed
evaluation and report in `research/multilingual`. Original study metrics remain
unchanged and can be reproduced using original benchmark mode.

## Artifacts

- `research/option2-study/report.md`: design, actual means/SD and interpretation.
- `results.json`: all nine histories, rankings, seed metrics and limitations.
- `paired-differences.json`: matched-seed comparisons; no significance claim.
- `mined-negatives.json`: training-only IDs, explicitly unjudged.
- `verification.json` and `sample-output.json`: reloaded-checkpoint and API checks.
- `storage/option2-study/model`: validation-selected checkpoint; excluded from ZIP.

Three seeds give a limited estimate of training variability. The data-size arm
also performs more optimizer steps at the same epoch budget; this is not an
equal-compute ablation. Mined negatives can still be false negatives despite
similarity filters. Validation reuse and unreviewed alignments remain limitations.

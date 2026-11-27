# Concept-level English search

## What changed

The Retrieval page now offers **English concepts · translation-assisted search**.
It searches existing, attributed M. N. Dutt English translations and returns the
linked canonical Sanskrit records. No new dataset, provider call, translation,
or model training was needed. The last-block fine-tuned MiniLM checkpoint is
unchanged. This improves the retrieval pipeline, not the encoder's intrinsic
English–Sanskrit alignment. Original and Sanskrit token-window modes remain intact.

Translations are divided into 128-token windows with 24-token overlap. Normalized
embeddings use cosine similarity and maximum-window passage aggregation. The
experiment compares Sanskrit dense, English translation dense, English BM25,
and three reciprocal-rank fusion policies (k=60, candidate depth=100). The
development-selected policy is translation dense alone; combining all streams
did not win development MRR. Returned fusion scores are not probabilities.

## New questions and judgments

`data/semantic/questions.json` contains 20 conceptual questions written before
retrieval or source passage inspection: six development, twelve test and two
out-of-domain diagnostics. They are not copied translations or passage lookups.
They **are AI-authored**, not independently authored by human evaluators.
The same assistant reviewed a finite candidate pool using English translations;
these are provisional relevance judgments, not expert Sanskrit validation.

The pool combines Sanskrit top 3, translation dense top 5 and English BM25 top 5.
Review used source IDs in sorted order rather than rank order. Positive relevance
grades and per-question rationales are in `data/semantic/judgments.json`.
Answer-bearing counterpositions count as relevant, not as endorsed truth. Shared
pool discoveries are documented. Outside-pool relevance is unknown, and incomplete
labels can bias comparisons toward pooled systems. Recall@5 and @10 happen to be
equal for the selected system on this pool; this is not proof of recall saturation.

No question or judgment was used in gradient training. Six configurations were
compared on development MRR; selection was saved before computing test metrics.
The test set is now inspected: future tuning requires a new held-out set.
Two unsupported questions are excluded from relevance metrics. Retrieval still
returns ranked candidates for them; these tests do not establish abstention.

## Actual twelve-question test results

| Method | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| Direct Sanskrit dense windows | 0.0792 | 0.1875 | 0.0875 |
| Translation dense, selected on dev | 0.6222 | 0.6250 | 0.4839 |
| English translation BM25 | 0.1694 | 0.1972 | 0.1138 |

Full six-policy results and per-query failures: `research/semantic/results.json`
and `report.md`. These are small, incomplete, AI-reviewed diagnostic results;
no significance or universal accuracy claim is justified. They cannot be directly
compared with earlier aligned-translation benchmark scores. Evaluating the new
translation index with its own exact English strings would be an exact-match
leakage test, not evidence of semantic improvement, so we do not do that.

The selected mode still misses all judged positives in its top ten for promise
keeping (sem-07), mercy toward defeated opponents (sem-10), and family-biased
judgment (sem-11). Generic wording, contextual narrative and underrepresented
answers remain failure modes. Several other questions retrieve only partial
evidence. In particular, sem-13's retrieved evidence includes a counterposition
favoring luck over effort: retrieval relevance is not agreement with the query's
premise or a sufficient basis for an unqualified generated answer.

## Run and reproduce

After restoring/training `storage/option2-encoder-v2` and building its Sanskrit
windows as described in README:

```powershell
.\.venv\Scripts\python.exe scripts/semantic_benchmark.py build
.\.venv\Scripts\python.exe scripts/semantic_benchmark.py configure
.\.venv\Scripts\python.exe scripts/verify_semantic.py
```

`build` writes derived translation indexes only. `configure` restores the saved
development-selected policy and verifies benchmark hashes. `verify_semantic`
recomputes metrics, compares actual API rankings for all twelve test questions,
checks every translation window against the original text and token budget, and
reloads 32 vectors. No paid calls. Existing experiment artifacts are preserved.

For a **new versioned experiment**, change the output/data paths in a versioned
runner, author questions first, run `pool`, review labels, then run `evaluate`.
The runner deliberately refuses to overwrite completed pools/results. Do not
change old labels and claim the original evaluation is untouched. Index/model
fingerprints and benchmark hashes make drift visible.

API example: `POST /api/option2/search` with
`{"query":"Why might patience be better than revenge?","passage_mode":"bilingual","limit":10}`.
English input only; use `chunked` plus explicit `iast` for Roman Sanskrit.
The Study checkpoint does not have this index; the UI offers it only in Retrieval.

## Next research step

Have independent readers author new questions and grade a deeper, blinded pool,
including unpooled retrieval systems and random negatives. Measure question-level
uncertainty and direct Sanskrit-only alignment separately. Improving the English
metadata path does not eliminate Sanskrit semantic errors or translation errors.
Local Mistral remains optional, unchanged and not fine-tuned. Its conservative
lexical generation gate can still abstain on valid paraphrases; no faithfulness
improvement is claimed here.

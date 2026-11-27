# Option 2 — projection pilot baseline

This is the assignment track implemented by Crosslingual / Sanskrit Retrieval Lab.
The frontend is dedicated to trained Itihāsa retrieval, measured experiments,
dataset provenance and methodology. No paid API is required.

## Dataset

The assignment suggests Sanskrit-English aligned corpora. We selected the original
[Itihāsa GitHub repository](https://github.com/rahular/itihasa), pinned to
`37df077a80c83dbba1598afbdb079674b9bf6daa`. Its six files contain 93,030 pairs.
The original author's [dataset card](https://huggingface.co/datasets/rahular/itihasa/blob/4808dffb73a50aa9a659351c03497b33acb27ead/README.md)
declares Apache-2.0. GitHub itself has no LICENSE file; this declaration is our
licensing basis, not a licence inferred from a third-party aggregate.

Credit: Aralikatte, de Lhoneux, Kunchukuttan, and Søgaard, WAT 2021,
[Itihasa: A large-scale corpus for Sanskrit to English translation](https://aclanthology.org/2021.wat-1.22/).
The authors attribute English translations to M. N. Dutt. Retain attribution,
the downloaded Apache licence, and the source manifest when redistributing data.
No canonical chapter/verse identifiers are supplied by these aligned files;
we use source split/line IDs and never manufacture verse references.

Raw bytes live in ignored `data/raw/itihasa`; URLs, SHA256 checksums, sizes and
retrieval time are in `data/manifests/itihasa.json`. Processed subset files are in
`data/option2`, with independent hashes. No user documents are used for training.

## Preparation and experimental design

Preserve upstream train/dev/test. Deduplicate normalized Sanskrit OR case-folded
English across the full source splits before sampling, with test then dev priority.
NFC and whitespace normalization only; use Devanagari for this encoder experiment.
Sample with seed 42: 1,024 train, 128 dev, 256 test pairs. Empty/repeated records
excluded: 333 train, 14 dev, 27 test. Exact dedup does not establish absence of
near-duplicate or narrative overlap. The original split is randomized, not by book.

English translations act as queries and their aligned Sanskrit as positives.
This is translation retrieval, a useful cross-lingual proxy, not a human-reviewed
natural-language question benchmark. Evaluation ranks against the 256 held-out
Sanskrit passages. Only one positive is judged per query; alternatives may be valid.
English translations are never included in candidate embeddings or lexical indexes.

## Model and training

Base: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Existing local cache, 384 dimensions,
CPU support, and SentenceTransformers compatibility make it a practical baseline.
Multilingual branding does not establish Sanskrit competence.

CPU run trains a shared 384×384 bias-free linear projection (147,456 parameters)
over frozen base embeddings. Identity initialization; symmetric cross-entropy
contrastive loss; cosine-normalized embeddings; temperature 0.05; in-batch negatives;
AdamW at 0.001, weight decay 0.01; batch 32; seed 42; 20 epochs. The transformer
weights do not change. This is projection adaptation, not full encoder fine-tuning.
In-batch negatives may include semantically related false negatives. Hard-negative
mining and full/partial transformer fine-tuning are future comparisons.

Select checkpoint by dev MRR@10 only, then evaluate test once. FAISS IndexFlatIP
provides cosine ranking. Compare BM25, base dense, trained dense, and RRF hybrid
(k=60, top-10 component lists). BM25 uses documented IAST token normalization;
weak English-to-Sanskrit lexical performance is expected. No hyperparameters were
selected from test results. Tokenization/truncation counts are recorded at 128 tokens.

## Reproduce

From the repository root, with the backend installed and dense dependencies:

```powershell
.\.venv\Scripts\python.exe scripts/download_itihasa.py
.\.venv\Scripts\python.exe scripts/option2.py prepare
.\.venv\Scripts\python.exe scripts/option2.py train
.\.venv\Scripts\python.exe scripts/option2.py search "the king and his sons"
.\.venv\Scripts\python.exe scripts/verify_option2.py
.\.venv\Scripts\python.exe scripts/export_option2.py
.\.venv\Scripts\python.exe -m pytest backend/tests -q
```

Preparation and training refuse to overwrite prior outputs. To repeat use
`prepare --output data/option2-repeat` and
`train --data data/option2-repeat --output storage/option2-repeat`.
`--download` permits base model fetching on a clean machine. `--device cuda`
supports Colab GPU; the checked-in notebook documents setup. Colab execution
has not been tested in this local Windows session.

This pilot's saved model lives at `storage/option2-run/model`; it is a complete
SentenceTransformer checkpoint. The API demo reads this model independently of
any separate corpus index. It uses the same text preparation and normalized vectors as the
experiment. Restart the backend after training. Open Retrieval at `/` and measured
comparisons at `/experiments`.

`GET /api/option2/summary` returns real saved metrics or a not-trained state.
`POST /api/option2/search` accepts `{ "query": "the king", "limit": 5 }`.
No training or arbitrary filesystem paths are exposed via HTTP.

## Outputs and release limits

Run configuration, dependency versions, loss history, validation selection,
dataset hashes, per-query rankings and truncation counts: `storage/option2-run/results.json`.
Report: `storage/option2-run/report.md`; submission copies: `research/option2/`.
Results show a single bounded experiment, not statistical significance or broad
Sanskrit understanding. Unsupported queries still return nearest neighbours and
the demo warns that these are unverified candidates. Generation is not evaluated.

Next milestone: independently reviewed question qrels, near-duplicate audits,
full-corpus retrieval evaluation, then compare projection training against updating
the last transformer block on a T4. Preserve the current test results as a completed
experiment; use a new untouched test set if iterating based on its failures.

## Windows dependency repair

During this session Windows application control rejected the existing
`pydantic_core 2.50.2` binary, including after reinstalling it. Installing compatible
`pydantic 2.12.3` / `pydantic_core 2.41.4` restored imports and the backend test
suite. The Windows lock file now records these working versions. No Windows
security settings were changed. The standalone training module does not require
Pydantic, so model training was unaffected.

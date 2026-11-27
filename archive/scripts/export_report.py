"""Generate a report and CSV from actual stored experiments, never placeholders."""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from app.config import ROOT


def main():
    latest = {}
    for path in sorted((ROOT / "research/results").glob("*.json"), key=lambda p: p.stat().st_mtime):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["config"].get("lexical_representation") == "iast-lemmas-compact-passage-v2":
            latest[result["config"]["method"]] = result
    if not latest:
        raise SystemExit("No current experiments. Run scripts/run_evaluation.py first.")
    output = ROOT / "research/reports"
    output.mkdir(parents=True, exist_ok=True)
    keys = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
    table = ["| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Evaluated |", "|---|---:|---:|---:|---:|---:|"]
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(["experiment_id", "method", *keys, "evaluated", "human_reviewed"])
    category_lines, errors, traces = [], [], []
    for method in ("bm25", "dense", "hybrid"):
        r = latest.get(method)
        if r is None or r["metrics"] is None:
            table.append(f"| {method} | pending | pending | pending | pending | 0 |")
            continue
        values = [r["metrics"][k] for k in keys]
        table.append(f"| {method} | " + " | ".join(f"{v:.4f}" for v in values) + f" | {r['evaluated_questions']} |")
        writer.writerow([r["experiment_id"], method, *values, r["evaluated_questions"], r["human_reviewed_questions"]])
        groups = defaultdict(list)
        for q in r["queries"]:
            groups[q["category"]].append(q)
            if q["missed"] and len([x for x in errors if x.startswith(f"- {method}:")]) < 4:
                errors.append(f"- {method}: `{q['question_id']}` — {q['query']} — missed {', '.join(q['missed'])}.")
        for category, rows in groups.items():
            mean = sum(q["metrics"]["recall@10"] for q in rows) / len(rows)
            category_lines.append(f"- {method}, {category}: Recall@10 = {mean:.4f}, n = {len(rows)}.")
        traces.append(f"- {method}: [{r['experiment_id']}](../results/{r['experiment_id']}.json), {r['timestamp']}.")
    report = """# Crosslingual retrieval study — diagnostic report

## 1. Abstract
This local research prototype compares lexical, dense, and fused retrieval over
a small attributed Sanskrit corpus. The measurements below were computed from
actual runs. The relevance annotations are agent-created candidates, not human
reviewed. No general retrieval-quality or statistical significance claim follows.

## 2. Research question
How do BM25, multilingual sentence embeddings, and reciprocal rank fusion behave
on direct lookup, script variation, source lemmas, and English paraphrases in a
small Sanskrit-only collection?

## 3. Dataset and provenance
186 records from four DCS Yoga Sūtra CoNLL-U chapter files, revision
`8aeed5a1343d0e48b64eb32af8c00e8c6eb29359`. Attribution: Oliver Hellwig, DCS.
Upstream explicitly declares CC BY 4.0 for dcs/data and child directories.
Original IAST is verbatim. Devanagari is generated; lemma annotations are copied
separately. No English translations are included. Source numbering has gaps;
this is not a claim of a complete or independently verified critical edition.

## 4. Retrieval methods
BM25Okapi (k1=1.5, b=0.75) over NFC, lowercased, IAST-normalized Unicode tokens,
source lemmas, metadata, and a compact whole-passage alias. Dense uses
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, CPU, 384-dimensional normalized
embeddings and FAISS IndexFlatIP cosine search. Hybrid uses RRF k=60 and up to
50 candidates per component. No raw-score mixing or probability claim.

## 5. Experimental design
34 fixed diagnostic candidates: 20 direct/Devanagari lookups, four lemma queries,
eight English or multiple-passage queries, and two unsupported questions.
32 have draft positive judgments and are included in diagnostic aggregates.
Two without positive judgments are excluded. Zero questions are human-reviewed.
The set is development material, not a held-out test set; a joined-script issue
was fixed during development. Parameters were not optimized for reported gains.

## 6. Metrics
Binary Recall@5 and Recall@10 divide retrieved relevant IDs by all known relevant
IDs. MRR@10 uses the first relevant rank. nDCG@10 uses gain 2^grade−1 and log2
discount, normalized by the ideal ranking. Repeated IDs are deduplicated.
Missing corpus IDs invalidate an experiment. Retrieval failures are recorded;
they are not silently reported as successful zero-valued runs.

## 7. Actual results

""" + "\n".join(table) + "\n\n### By query category\n\n" + "\n".join(category_lines) + "\n\n### Experiment provenance\n\n" + "\n".join(traces) + """

## 8. Error analysis
Below are concrete missed judgments from saved rankings. The annotations themselves
need independent review. English search is especially under-supported because
the corpus contains no English translation; a multilingual model is not evidence
of Sanskrit competence. Direct lookup is easier and inflates aggregate results.

""" + "\n".join(errors) + """

## 9. Limitations
Small, single-text corpus; no human-reviewed qrels; no untouched test split;
no independent edition collation; no generation faithfulness measurements;
no uncertainty calibration. Near neighbors from dense search can be irrelevant.
No significance testing is justified. Floating-point rankings can vary by hardware
and dependency version. Saved manifests, model revision, and dependency snapshots
improve reproducibility but do not guarantee bit-identical results everywhere.

## 10. Future research
Human-review and expand relevance judgments; acquire attributed, reusable parallel
translations; add a second independently documented text; freeze train/dev/test
splits before model comparisons; evaluate unsupported-query abstention separately;
consider externally validated sandhi adapters and generation faithfulness review.
"""
    (output / "retrieval-study.md").write_text(report, encoding="utf-8")
    (output / "metrics.csv").write_text(csv_buffer.getvalue(), encoding="utf-8")
    print("Generated research/reports/retrieval-study.md and metrics.csv from saved experiments")


if __name__ == "__main__":
    main()

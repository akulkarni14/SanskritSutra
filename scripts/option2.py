"""Prepare, train, evaluate and query Option 2 without a paid API."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from app.config import ROOT, MODEL, REVISION, STORAGE
from app.embedding_assignment import prepare, load_rows, evaluate_vectors, clean
from app.evaluation import metrics
from app.nlp import tokens


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def train(args):
    import torch
    from sentence_transformers import SentenceTransformer, models
    from rank_bm25 import BM25Okapi
    if args.output.exists():
        raise ValueError("Run directory exists; choose a new --output")
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    started = time.monotonic()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows = {s: load_rows(args.data / f"{s}.jsonl") for s in ("train", "dev", "test")}
    for split in rows:
        digest = hashlib.sha256((args.data / f"{split}.jsonl").read_bytes()).hexdigest()
        if digest != manifest["files"][split]["sha256"]:
            raise ValueError("Dataset hash mismatch")
    if len(rows["train"]) < args.batch_size or args.batch_size < 2:
        raise ValueError("Need at least one batch with two distinct positive pairs")
    model = SentenceTransformer(MODEL, revision=REVISION, cache_folder=str(STORAGE / "models"),
                                local_files_only=not args.download, device=args.device, trust_remote_code=False)
    model.max_seq_length = 128
    vectors = {}
    truncation = {}
    # Do not inspect test metrics during training or checkpoint selection.
    for split in rows:
        vectors[split] = {}
        for language in ("english", "sanskrit"):
            texts = [r[language] for r in rows[split]]
            lengths = [len(model.tokenizer.encode(t, truncation=False)) for t in texts]
            truncation[f"{split}/{language}"] = {"over_128": sum(n > 128 for n in lengths), "mean_tokens": float(np.mean(lengths))}
            vectors[split][language] = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        print(f"Encoded {split}: {len(rows[split])} pairs", flush=True)
    dim = vectors["train"]["english"].shape[1]
    head = torch.nn.Linear(dim, dim, bias=False).to(args.device)
    with torch.no_grad():
        head.weight.copy_(torch.eye(dim, device=args.device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=.01)
    train_en = torch.tensor(vectors["train"]["english"], device=args.device)
    train_sa = torch.tensor(vectors["train"]["sanskrit"], device=args.device)

    def project(value):
        with torch.no_grad():
            return torch.nn.functional.normalize(head(torch.tensor(value, device=args.device)), dim=1).cpu().numpy()

    best_score, best, history = -1., None, []
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(train_en), device=args.device)
        losses = []
        for batch in permutation.split(args.batch_size):
            if len(batch) < 2:
                continue
            q = torch.nn.functional.normalize(head(train_en[batch]), dim=1)
            d = torch.nn.functional.normalize(head(train_sa[batch]), dim=1)
            logits = q @ d.T / .05
            labels = torch.arange(len(batch), device=args.device)
            loss = (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels)) / 2
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        dev = evaluate_vectors(project(vectors["dev"]["english"]), project(vectors["dev"]["sanskrit"]), rows["dev"])
        history.append({"epoch": epoch+1, "loss": float(np.mean(losses)), "dev": dev["metrics"]})
        if dev["metrics"]["mrr@10"] > best_score:
            best_score = dev["metrics"]["mrr@10"]
            best = copy.deepcopy(head.state_dict())
            best_epoch = epoch+1
        print(json.dumps(history[-1]), flush=True)
    head.load_state_dict(best)
    baseline = evaluate_vectors(vectors["test"]["english"], vectors["test"]["sanskrit"], rows["test"])
    after = evaluate_vectors(project(vectors["test"]["english"]), project(vectors["test"]["sanskrit"]), rows["test"])
    lexical = BM25Okapi([tokens(r["sanskrit"]) for r in rows["test"]])
    lexical_rows, hybrid_rows = [], []
    for row, dense_result in zip(rows["test"], after["queries"]):
        scores = lexical.get_scores(tokens(row["english"]))
        ranking = [rows["test"][i]["id"] for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:10]
        fusion = {}
        for ids in (ranking, dense_result["retrieved"]):
            for rank, pid in enumerate(ids, 1):
                fusion[pid] = fusion.get(pid, 0) + 1 / (60 + rank)
        fused = sorted(fusion, key=lambda pid: (-fusion[pid], pid))
        for target, ids in ((lexical_rows, ranking), (hybrid_rows, fused[:10])):
            target.append({"id": row["id"], "retrieved": ids, "metrics": metrics(ids, {row["id"]: 1})})
    def aggregate(values):
        return {"metrics": {k: float(np.mean([r["metrics"][k] for r in values])) for k in values[0]["metrics"]}, "queries": values}
    # Dense layer sees unnormalized encoder output on inference; cosine direction
    # is unchanged because the trained projection is linear and has no bias.
    projection = models.Dense(dim, dim, bias=False, activation_function=torch.nn.Identity())
    projection.linear.load_state_dict({"weight": best["weight"].cpu()})
    model.add_module("option2_projection", projection)
    model.add_module("option2_normalize", models.Normalize())
    model.save(str(args.output / "model"))
    np.save(args.output / "documents.npy", project(vectors["test"]["sanskrit"]))
    write(args.output / "documents.json", rows["test"])
    result = {"timestamp": datetime.now(timezone.utc).isoformat(), "dataset": manifest,
              "dataset_source": json.loads((ROOT / "data/manifests/itihasa.json").read_text(encoding="utf-8")),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "base_model": MODEL, "revision": REVISION, "trainable_parameters": dim*dim,
              "training": "shared linear projection, frozen transformer, symmetric in-batch InfoNCE, temperature .05",
              "selected_epoch": best_epoch, "selection_metric": "dev MRR@10", "history": history,
              "truncation": truncation, "seconds": time.monotonic()-started,
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "sentence-transformers", "numpy", "faiss-cpu")},
              "results": {"bm25": aggregate(lexical_rows), "base_dense": baseline, "trained_dense": after, "trained_hybrid": aggregate(hybrid_rows)},
              "limitations": ["Translation retrieval proxy, not human-reviewed natural questions", "One aligned positive per query; other relevant passages unjudged", "Exact dedup only; near duplicates and pretraining contamination possible", "Bounded held-out candidate pool, not full 93k retrieval", "Projection training only; transformer frozen", "No semantic faithfulness claim"]}
    write(args.output / "results.json", result)
    report = ["# Option 2: Sanskrit-English embedding experiment", "", "Actual measured run. Shared projection trained with symmetric contrastive loss; encoder frozen.",
              f"Selected epoch: {best_epoch} using development MRR@10. Test candidates/queries: {len(rows['test'])}.", "", "| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |", "|---|---:|---:|---:|---:|"]
    for method, value in result["results"].items():
        report.append("| " + method + " | " + " | ".join(f"{v:.4f}" for v in value["metrics"].values()) + " |")
    report += ["", "## Limitations", *["- "+s for s in result["limitations"]], "", "## Failure cases"]
    for r in after["queries"]:
        if r["metrics"]["recall@10"] == 0:
            report.append(f"- {r['id']}: {r['query']} (top candidate: {r['retrieved'][0]})")
            if len(report) > 32:
                break
    (args.output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({k: v["metrics"] for k, v in result["results"].items()}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=Path, default=ROOT / "data/option2")
    prep.add_argument("--train-size", type=int, default=1024)
    prep.add_argument("--dev-size", type=int, default=128)
    prep.add_argument("--test-size", type=int, default=256)
    run = sub.add_parser("train")
    run.add_argument("--data", type=Path, default=ROOT / "data/option2")
    run.add_argument("--output", type=Path, default=ROOT / "storage/option2-run")
    run.add_argument("--epochs", type=int, default=20)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--learning-rate", type=float, default=.001)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run.add_argument("--download", action="store_true")
    query = sub.add_parser("search")
    query.add_argument("query")
    query.add_argument("--run", type=Path, default=ROOT / "storage/option2-run")
    args = parser.parse_args()
    if args.command == "prepare":
        if min(args.train_size, args.dev_size, args.test_size) < 1:
            parser.error("Split sizes must be positive")
        print(json.dumps(prepare(ROOT / "data/raw/itihasa", args.output, (args.train_size, args.dev_size, args.test_size)), indent=2))
    elif args.command == "train":
        if args.epochs < 1:
            parser.error("epochs must be positive")
        train(args)
    else:
        from app.option2_demo import AssignmentDemo
        print(json.dumps(AssignmentDemo(args.run).search(clean(args.query)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Actual last-block fine-tuning; fixed expanded test evaluation and export."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from safetensors.torch import load_file
from app.config import ROOT, STORAGE, MODEL, REVISION
from app.embedding_assignment import load_rows, prepare
from app.encoder_training import unfreeze_last_block, contrastive_loss
from app.evaluation import metrics
from app.nlp import tokens


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def ranked(q, d, docs, queries, query_text=None):
    import faiss
    index = faiss.IndexFlatIP(d.shape[1]); index.add(np.asarray(d, dtype="float32"))
    scores, indices = index.search(np.asarray(q, dtype="float32"), min(10, len(docs)))
    rows = [{"id": r["id"], "query": query_text[i] if query_text else r["english"],
             "retrieved": [docs[j]["id"] for j in indices[i] if j >= 0], "top_score": float(scores[i][0])} for i, r in enumerate(queries)]
    return aggregate(rows, len(docs))


def aggregate(rows, candidates):
    for r in rows:
        r["metrics"] = metrics(r["retrieved"], {r["id"]: 1})
    return {"metrics": {k: float(np.mean([r["metrics"][k] for r in rows])) for k in rows[0]["metrics"]},
            "queries": rows, "candidate_count": candidates, "evaluated_queries": len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/option2-encoder")
    parser.add_argument("--output", type=Path, default=STORAGE / "option2-encoder")
    parser.add_argument("--projection-run", type=Path, default=STORAGE / "option2-run")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0:
        parser.error("Require epochs >=1, batch size >=2 and positive learning rate")
    if args.output.exists():
        raise ValueError("Output exists; preserve experiments by choosing a new --output")
    if not (args.data / "manifest.json").exists():
        prepare(ROOT / "data/raw/itihasa", args.data, (1024, 128, 20000), seed=42)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    data = {s: load_rows(args.data / f"{s}.jsonl") for s in ("train", "dev", "test")}
    for split in data:
        if hashlib.sha256((args.data / f"{split}.jsonl").read_bytes()).hexdigest() != manifest['files'][split]['sha256']:
            raise ValueError("Dataset hash mismatch")
    # Match the projection baseline's training/dev data exactly. Its test queries
    # have already been inspected, so exclude those from this new comparison.
    previous = json.loads((args.projection_run / "results.json").read_text(encoding="utf-8"))
    for split in ("train", "dev"):
        if manifest["files"][split]["sha256"] != previous["dataset"]["files"][split]["sha256"]:
            raise ValueError("Projection comparator must use identical train/dev pairs")
    previous_ids = {r["id"] for r in previous["results"]["trained_dense"]["queries"]}
    queries = [r for r in data["test"] if r["id"] not in previous_ids][:512]
    if len(queries) < 512:
        raise ValueError("Need 512 previously unexamined test queries")
    args.output.mkdir(parents=True)
    write(args.output / "protocol.json", {"frozen_before_training": datetime.now(timezone.utc).isoformat(),
          "query_ids": [r["id"] for r in queries], "excluded_prior_test_ids": sorted(previous_ids),
          "selection": "dev MRR@10 only", "epochs": args.epochs, "learning_rate": args.learning_rate,
          "candidate_count": len(data["test"]), "seed": args.seed})
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    started = time.monotonic()
    model = SentenceTransformer(MODEL, revision=REVISION, cache_folder=str(STORAGE / "models"), local_files_only=not args.download, device=args.device)
    model.max_seq_length = 128
    block = unfreeze_last_block(model)
    initial = {k: v.detach().cpu().clone() for k, v in block.state_dict().items()}
    trained_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=.01)

    def encode(texts):
        model.eval()
        return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    docs = data["test"]
    # Base test vectors are cached without calculating test scores; test scoring
    # happens only after checkpoint selection.
    print(f"Encoding base candidate pool: {len(docs)}", flush=True)
    base_docs = encode([r["sanskrit"] for r in docs])
    base_queries = encode([r["english"] for r in queries])
    best, best_score, best_epoch, history = None, -1., None, []
    for epoch in range(args.epochs):
        model.eval(); block.train()
        order = torch.randperm(len(data["train"])).tolist()
        losses = []
        for offset in range(0, len(order), args.batch_size):
            batch = [data["train"][i] for i in order[offset:offset+args.batch_size]]
            if len(batch) < 2:
                continue
            inputs = model.tokenize([r["english"] for r in batch] + [r["sanskrit"] for r in batch])
            inputs = {k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            vectors = model(inputs)["sentence_embedding"]
            loss = contrastive_loss(vectors[:len(batch)], vectors[len(batch):])
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
            optimizer.step(); losses.append(float(loss.detach().cpu()))
            if offset % (args.batch_size * 16) == 0:
                print(f"epoch={epoch+1} pairs={offset+len(batch)} loss={losses[-1]:.4f}", flush=True)
        dev = ranked(encode([r["english"] for r in data["dev"]]), encode([r["sanskrit"] for r in data["dev"]]), data["dev"], data["dev"])
        history.append({"epoch": epoch+1, "loss": float(np.mean(losses)), "dev": dev["metrics"]})
        if dev["metrics"]["mrr@10"] > best_score:
            best_score, best_epoch = dev["metrics"]["mrr@10"], epoch+1
            best = {k: v.detach().cpu().clone() for k, v in block.state_dict().items()}
        write(args.output / "training-progress.json", history)
        print(json.dumps(history[-1]), flush=True)
    block.load_state_dict(best)
    delta = sum(float((best[k]-initial[k]).float().square().sum()) for k in best) ** .5
    if delta <= 0:
        raise ValueError("Encoder weights did not change")
    model.eval(); model.save(str(args.output / "model"))
    # Canonical evaluation matches CPU API/reload checks even after GPU training.
    model.to('cpu')
    print("Encoding fine-tuned test candidate pool", flush=True)
    trained_docs = encode([r["sanskrit"] for r in docs])
    trained_queries = encode([r["english"] for r in queries])
    after = ranked(trained_queries, trained_docs, docs, queries)
    base = ranked(base_queries, base_docs, docs, queries)
    weights = load_file(str(args.projection_run / "model/2_Dense/model.safetensors"))["linear.weight"].numpy()
    def project(v):
        projected = v @ weights.T
        return projected / np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12)
    projection = ranked(project(base_queries), project(base_docs), docs, queries)
    lexical = BM25Okapi([tokens(r["sanskrit"]) for r in docs])
    lex_rows, hybrid_rows = [], []
    for r, dense in zip(queries, after["queries"]):
        scores = lexical.get_scores(tokens(r["english"]))
        ids = [docs[i]["id"] for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:10]
        fusion = {}
        for ranking in (ids, dense["retrieved"]):
            for position, pid in enumerate(ranking, 1):
                fusion[pid] = fusion.get(pid, 0) + 1/(60+position)
        combined = sorted(fusion, key=lambda pid: (-fusion[pid], pid))[:10]
        lex_rows.append({"id": r["id"], "query": r["english"], "retrieved": ids})
        hybrid_rows.append({"id": r["id"], "query": r["english"], "retrieved": combined})
    # Script mismatch diagnostics: surface lookup, not semantic research questions.
    from indic_transliteration import sanscript
    script_rows = queries[:64]
    iast = [sanscript.transliterate(r["sanskrit"], sanscript.DEVANAGARI, sanscript.IAST) for r in script_rows]
    scripts = {"devanagari_surface_lookup": ranked(encode([r["sanskrit"] for r in script_rows]), trained_docs, docs, script_rows, [r["sanskrit"] for r in script_rows]),
               "iast_surface_lookup": ranked(encode(iast), trained_docs, docs, script_rows, iast)}
    truncation = {}
    for split, rows in (("train", data["train"]), ("dev",data["dev"]), ("test_queries",queries)):
        for language in ("english", "sanskrit"):
            lengths = [len(model.tokenizer.encode(r[language], truncation=False)) for r in rows]
            truncation[f"{split}/{language}"] = {"over_128": sum(n>128 for n in lengths), "mean_tokens": float(np.mean(lengths))}
    result = {"timestamp": datetime.now(timezone.utc).isoformat(), "training_mode": "last_transformer_block",
              "dataset": manifest, "dataset_source": json.loads((ROOT/'data/manifests/itihasa.json').read_text(encoding='utf-8')),
              "config": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, "base_model": MODEL, "revision": REVISION,
              "training": "Last transformer block fine-tuned; other encoder layers frozen; symmetric in-batch contrastive loss, temperature .05",
              "evaluation_device": "cpu",
              "trainable_parameters": trained_parameters, "encoder_weight_change_l2": delta,
              "selected_epoch": best_epoch, "selection_metric": "dev MRR@10", "history": history,
              "candidate_count": len(docs), "evaluated_queries": len(queries), "query_ids": [r['id'] for r in queries],
              "benchmark": "512 new English translation queries against complete cleaned upstream test split; prior 256 queries excluded",
              "truncation": truncation, "script_diagnostics": scripts,
              "seconds": time.monotonic()-started, "python": platform.python_version(), "platform": platform.platform(),
              "versions": {p:importlib.metadata.version(p) for p in ('torch','sentence-transformers','numpy','faiss-cpu')},
              "results": {"bm25":aggregate(lex_rows,len(docs)), "base_dense":base,"projection_dense":projection,"trained_dense":after,"trained_hybrid":aggregate(hybrid_rows,len(docs))},
              "limitations": ["English translations are proxy queries, not human-reviewed research questions", "One aligned positive per query; other relevant passages unjudged", "Exact dedup only; near duplicates and pretraining contamination possible", "Complete cleaned test candidate pool, not full 93k corpus", "Single-seed experiment; no statistical significance claim", "Last transformer block updated; other layers frozen", "No generated-answer faithfulness evaluation"]}
    write(args.output/'results.json', result); write(args.output/'documents.json',docs)
    np.save(args.output/'documents.npy',trained_docs)
    print(json.dumps({k:v['metrics'] for k,v in result['results'].items()},indent=2),flush=True)


if __name__ == '__main__':
    main()

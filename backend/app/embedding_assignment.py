"""Option 2: aligned retrieval data, trainable embeddings, and honest evaluation."""
import hashlib
import json
import random
import unicodedata
from pathlib import Path
import numpy as np
from .evaluation import metrics


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare(raw, output, limits=(1024, 128, 256), seed=42):
    """Preserve upstream splits; remove repeated Sanskrit OR English across splits.

    Test gets priority over dev/train. Exact checks cover the full upstream data
    before deterministic sampling. Near-duplicate leakage is not ruled out.
    """
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise ValueError("Prepared dataset exists; use a new output directory")
    seen_sa, seen_en, splits, audit = set(), set(), {}, {}
    for split, limit in reversed(list(zip(("train", "dev", "test"), limits))):
        sa = (raw / f"{split}.sn").read_text(encoding="utf-8").splitlines()
        en = (raw / f"{split}.en").read_text(encoding="utf-8").splitlines()
        if len(sa) != len(en):
            raise ValueError(f"Unaligned file lengths: {split}")
        rows = []
        for line, (s, e) in enumerate(zip(sa, en), 1):
            s, e = clean(s), clean(e)
            if not s or not e or s in seen_sa or e.casefold() in seen_en:
                continue
            seen_sa.add(s); seen_en.add(e.casefold())
            rows.append({"id": f"itihasa-{split}-{line}", "sanskrit": s, "english": e,
                         "source_split": split, "source_line": line, "review_status": "upstream-alignment-not-independently-reviewed"})
        audit[split] = {"original": len(sa), "eligible": len(rows), "excluded": len(sa)-len(rows)}
        random.Random(seed).shuffle(rows)
        splits[split] = rows[:limit]
        if not splits[split]:
            raise ValueError(f"Empty split: {split}")
    files = {}
    for split, rows in splits.items():
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
        files[split] = {"count": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {"version": "itihasa-aligned-v1", "seed": seed, "files": files, "audit": audit,
                "task": "English translation to Sanskrit aligned-passage retrieval; proxy for natural-question search",
                "normalization": "NFC + whitespace; Sanskrit remains Devanagari", "split_policy": "upstream splits; exact dedup test > dev > train before sampling"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_vectors(query_vectors, document_vectors, rows):
    query_array = np.asarray(query_vectors, dtype="float32")
    document_array = np.asarray(document_vectors, dtype="float32")
    try:
        import faiss
        index = faiss.IndexFlatIP(document_array.shape[1])
        index.add(document_array)
        scores, positions = index.search(query_array, min(10, len(rows)))
    except (ImportError, OSError):
        # FAISS native wheels can be blocked by Windows application policy.
        # Normalized vectors have identical inner-product/cosine rankings.
        similarity = query_array @ document_array.T
        positions = np.argsort(-similarity, axis=1, kind="stable")[:, :min(10, len(rows))]
        scores = np.take_along_axis(similarity, positions, axis=1)
    details = []
    for i, row in enumerate(rows):
        ids = [rows[j]["id"] for j in positions[i] if j >= 0]
        details.append({"id": row["id"], "query": row["english"], "retrieved": ids,
                        "metrics": metrics(ids, {row["id"]: 1}), "top_score": float(scores[i][0])})
    return {"metrics": {k: float(np.mean([r["metrics"][k] for r in details])) for k in details[0]["metrics"]},
            "queries": details, "candidate_count": len(rows), "evaluated_queries": len(rows)}

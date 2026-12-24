"""Small, deployable lexical fallback for Itihasa search.

The trained sentence-transformer checkpoint is intentionally kept out of Git
and is too large for a reliable free Render instance. The aligned JSONL files
are tracked, so public deployments can still provide transparent BM25 search.
"""
from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from .config import DATA
from .nlp import tokens


class ItihasaLexicalFallback:
    def __init__(self, directory: Path = DATA / "option2-encoder"):
        self.rows: list[dict] = []
        seen: set[str] = set()
        for split in ("train", "dev", "test"):
            path = directory / f"{split}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("id") in seen:
                    continue
                seen.add(row["id"])
                self.rows.append(row)
        self.bm25 = BM25Okapi([tokens(f'{row.get("english", "")} {row.get("sanskrit", "")}') for row in self.rows])

    def search(self, query: str, limit: int = 6, requested_method: str = "bm25") -> dict:
        scores = self.bm25.get_scores(tokens(query))
        ranked = sorted(enumerate(scores), key=lambda item: (-float(item[1]), self.rows[item[0]]["id"]))
        results = []
        for rank, (index, score) in enumerate(ranked[:limit], 1):
            row = self.rows[index]
            results.append({
                "id": row["id"],
                "sanskrit": row.get("sanskrit", ""),
                "english": row.get("english", ""),
                "source_split": row.get("source_split", "unknown"),
                "source_line": row.get("source_line"),
                "source_url": f"https://github.com/rahular/itihasa/blob/37df077a80c83dbba1598afbdb079674b9bf6daa/data/{row.get('source_split', 'train')}.sn#L{row.get('source_line', '')}",
                "licence": "Apache-2.0",
                "score": float(score),
                "rank": rank,
            })
        return {
            "query": query,
            "normalized_query": query,
            "method": "bm25-fallback",
            "results": results,
            "warning": (
                f"The trained dense checkpoint is unavailable on this deployment; "
                f"{requested_method} was served by the tracked Itihasa BM25 fallback. "
                "Scores are ranking signals, not calibrated probabilities."
            ),
        }

import math


def metrics(retrieved: list[str], relevant: dict[str, int]):
    """Binary recall/MRR, graded nDCG. Unjudged queries return None."""
    relevant = {pid: grade for pid, grade in relevant.items() if grade > 0}
    if not relevant:
        return None
    retrieved = list(dict.fromkeys(retrieved))
    def dcg(grades):
        return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))
    ideal = dcg(sorted(relevant.values(), reverse=True)[:10])
    return {"recall@5": len(set(retrieved[:5]) & relevant.keys()) / len(relevant),
            "recall@10": len(set(retrieved[:10]) & relevant.keys()) / len(relevant),
            "mrr@10": next((1 / i for i, pid in enumerate(retrieved[:10], 1) if pid in relevant), 0),
            "ndcg@10": dcg([relevant.get(pid, 0) for pid in retrieved[:10]]) / ideal}

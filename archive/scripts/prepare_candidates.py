"""Create a fixed diagnostic set once. This does NOT perform human annotation."""
import json
from app.config import DATA
from app.corpus import Corpus


def main():
    path = DATA / "evaluation/questions.jsonl"
    if path.exists():
        raise SystemExit("Candidate set already exists; refusing to overwrite fixed queries")
    corpus = Corpus()
    rows = []
    def add(query, category, relevant, language="sa-Latn"):
        rows.append({"question_id": f"candidate-{len(rows)+1:03d}", "query": query, "category": category,
                     "language": language, "relevant": {pid: 1 for pid in relevant}, "dataset_version": "candidate-v1",
                     "review_status": "unreviewed", "annotation_notes": "Agent-created diagnostic candidate; source lookup mechanically checked, relevance awaits human review."})
    for p in corpus.passages[:10]:
        add(p.sanskrit_text, "direct-lookup", [p.passage_id])
        add(p.devanagari, "devanagari", [p.passage_id], "sa-Deva")
    for pid in ["dcs-50186", "dcs-50188", "dcs-50190", "dcs-50191"]:
        p = corpus.by_id[pid]
        add(" ".join(p.lemmas), "differing-surface-forms", [pid])
    for query, ids in [
        ("What is the definition of yoga?", ["dcs-50186"]),
        ("Restraint of the activities of the mind", ["dcs-50186"]),
        ("The seer abiding in its own nature", ["dcs-50187"]),
        ("What are the five kinds of mental activity?", ["dcs-50189", "dcs-50190"]),
        ("Perception inference and testimony", ["dcs-50191"]),
        ("Mistaken knowledge not based on an object's actual form", ["dcs-50192"]),
        ("Verbal knowledge without a corresponding object", ["dcs-50193"]),
        ("Compare error and conceptual construction", ["dcs-50192", "dcs-50193"]),
    ]:
        add(query, "multiple-passages" if len(ids) > 1 else "english-paraphrase", ids, "en")
    add("What does this corpus say about quantum computers?", "unsupported", [], "en")
    add("Give a translation of Bhagavad Gita 18.66", "unsupported", [], "en")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Saved {len(rows)} unreviewed diagnostic candidates; human-reviewed benchmark remains pending")


if __name__ == "__main__":
    main()

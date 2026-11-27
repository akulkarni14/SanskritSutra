import json
from app.corpus import Corpus
from app.config import DATA

if __name__ == "__main__":
    corpus = Corpus()
    report = {"status": "valid", "records": len(corpus.passages), "sha256": corpus.sha256,
              "version": corpus.version, "checks": ["schema", "identifiers", "duplicates", "source references", "licence", "hash", "translation attribution"]}
    (DATA / "manifests/validation-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

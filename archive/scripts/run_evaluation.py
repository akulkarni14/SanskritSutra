import argparse
import json
from app.corpus import Corpus
from app.retrieval import Retriever
from app.evaluation import run
from app.schemas import EvaluationRequest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    args = parser.parse_args()
    result = run(Retriever(Corpus()), EvaluationRequest(method=args.method))
    print(json.dumps({k: result[k] for k in ["experiment_id", "status", "metrics", "evaluated_questions", "human_reviewed_questions", "warning"]}, indent=2))

import argparse
import json
from app.corpus import Corpus
from app.retrieval import DenseIndex

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Allow model download from Hugging Face")
    args = parser.parse_args()
    print(json.dumps(DenseIndex(Corpus()).build(args.download), indent=2))

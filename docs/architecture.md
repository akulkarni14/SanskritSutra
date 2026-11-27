# Option 2 architecture

React/TypeScript/Vite → FastAPI → AssignmentDemo → local SentenceTransformer checkpoints and FAISS/vector indexes.
Standalone Python training and evaluation scripts share normalization and metric functions with the API.

- embedding_assignment.py prepares aligned splits and evaluates rankings.
- encoder_training.py trains selected transformer parameters.
- research_extensions.py supports projection ablations and multiple seeds.
- multilingual.py handles explicit IAST conversion and overlapping token windows.
- semantic_search.py provides English translation indexes and weighted rank fusion.
- option2_demo.py loads local checkpoints, searches, and validates explanation citations.
- generation.py contains optional provider adapters; model credentials remain backend-only.
- evaluation.py implements Recall@5/10, MRR@10 and graded nDCG@10.
- schemas.py validates the assignment search contract.
- errors.py defines index/checkpoint availability failures.

Immutable prepared data, checksummed manifests, local checkpoints, and JSON experiment artifacts are separate.
The API starts without a checkpoint and returns an actionable unavailable response for search.
Notebooks invoke the same scripts as the local CLI. Source packaging excludes local weights, secrets and unrelated files.

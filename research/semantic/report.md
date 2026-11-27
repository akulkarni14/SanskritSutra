# Concept-level semantic search diagnostic

Questions were written before candidate inspection; they are AI-authored and AI-judged, not human-validated. No questions or relevance labels were used for gradient training. Configuration selected on six development questions only.

| Method | Test Recall@5 | Test Recall@10 | Test MRR@10 | Test nDCG@10 |
|---|---:|---:|---:|---:|
| sanskrit_dense | 0.0792 | 0.0792 | 0.1875 | 0.0875 |
| translation_dense | 0.6222 | 0.6222 | 0.6250 | 0.4839 |
| translation_lexical | 0.1528 | 0.1694 | 0.1972 | 0.1138 |
| translation_hybrid | 0.2389 | 0.4222 | 0.5008 | 0.2966 |
| bilingual_hybrid | 0.2722 | 0.3347 | 0.4778 | 0.2638 |
| translation_weighted | 0.3514 | 0.6778 | 0.4884 | 0.4049 |

Dev-selected deployment: **translation_dense**.

## Failure analysis
- sem-07: 1 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-08: 1 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-09: 1 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-10: 2 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-11: 2 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-14: 1 judged relevant passages outside top 10; see saved rankings and judgment rationales.
- sem-18: 2 judged relevant passages outside top 10; see saved rankings and judgment rationales.

## Limits
- AI-authored questions and AI judgments, not independent human evaluation
- Finite pooled judgments are incomplete; unjudged passages counted as nonrelevant for scoring
- Pool combines compared systems and may favor them; no significance claim
- Translation-assisted retrieval uses existing English metadata, not improved Sanskrit-only embeddings
- Small thematic test set; generalization beyond these questions is unverified

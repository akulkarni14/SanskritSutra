# Evaluation boundaries

- The primary benchmark uses aligned English translations as retrieval queries, not independent natural questions.
- The separate conceptual benchmark is small and AI-authored; pooled relevance judgments lack expert validation.
- Broader English–Sanskrit retrieval remains error-prone. IAST conversion and windowing do not resolve semantic errors.
- Translation-assisted search requires attributed English translations and is evaluated separately.
- Exact-duplicate filtering does not exclude every near-duplicate.
- The local Mistral inference model is not fine-tuned; embedding training is the assignment's trained component.
- Citation-ID checks cannot establish semantic faithfulness.
- Source redistribution relies on the original author's dataset-card licence declaration; preserve the evidence in the manifest.

See the individual research reports for actual configurations, results and failed queries.

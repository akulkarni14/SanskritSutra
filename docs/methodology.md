# Methodology

SanskritSutra separates retrieval from interpretation. Retrieval is ranked evidence; generated explanations are optional and are not verified translations.

The Itihasa path uses the trained multilingual encoder and local vector artifacts. The DCS path supports BM25, local dense retrieval where available, and reciprocal-rank fusion. IAST and Devanagari are normalized for search while canonical records remain unchanged.

Recall, MRR, and nDCG describe a reviewed task and corpus only. Citation-ID validation confirms that an identifier exists in supplied evidence; it does not prove semantic faithfulness.

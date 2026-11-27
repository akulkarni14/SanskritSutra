# Option 2 data provenance

Source: [Itihāsa](https://github.com/rahular/itihasa), revision
37df077a80c83dbba1598afbdb079674b9bf6daa.
The dataset contains aligned Sanskrit and English passages from the Rāmāyaṇa and Mahābhārata.
The upstream English translation attribution is M. N. Dutt.

The original author's dataset card declares Apache-2.0; the GitHub repository does not contain a separate LICENSE.
Exact licence evidence, pinned dataset-card revision, attribution and file checksums are recorded in
[data/manifests/itihasa.json](../data/manifests/itihasa.json). Retain this distinction when redistributing.

The local download contains 93,030 aligned pairs. Scripts preserve upstream splits and remove exact cross-split
duplicates before deterministic sampling. Prepared experiment manifests record counts and exclusions.
Alignment quality and near-duplicate leakage still require review.

Independent semantic questions are AI-authored, with provisional pooled relevance labels.
They must not be described as expert-reviewed. Sanskrit and English source text retain upstream attribution.
Project code is MIT. Model provenance and revision are recorded in each experiment.

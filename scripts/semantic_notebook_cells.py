"""Shared executable semantic-search extension for the current Colab notebooks."""
import nbformat as nbf

def cells():
    return [nbf.v4.new_markdown_cell('''# Updated retrieval: IAST, long passages and conceptual questions
The earlier training experiment is preserved. This extension builds source-preserving
windows, then indexes attributed English translations using the same trained encoder.
No new gradient training is performed here. English metadata search is not evidence
that the model's Sanskrit-only alignment improved.

`data/semantic/questions.json` contains 6 development, 12 test and 2 unsupported
questions written before original passage inspection. They are AI-authored and
provisionally AI-judged, not independently human-validated. The original test set
has now been inspected; this is a reproduction, not a new unseen benchmark.
Never evaluate this English index using its own exact translations and call that
semantic improvement.'''),
        nbf.v4.new_code_cell('''# Build indexes for THIS checkpoint; explicitly reuse matching indexes on reruns.
from app.multilingual import fingerprint, VERSION as WINDOW_VERSION
from app.semantic_search import VERSION as TRANSLATION_VERSION
checkpoint_hash = fingerprint(output)
def matching_index(manifest_name, version, files):
    path = output/manifest_name
    if not path.exists() or not all((output/name).exists() for name in files):
        return False
    metadata = json.loads(path.read_text(encoding='utf-8'))
    return metadata.get('version') == version and metadata.get('fingerprint') == checkpoint_hash
if matching_index('chunk-manifest.json', WINDOW_VERSION, ['chunks.json','chunk-vectors.npy']):
    print('Reusing Sanskrit windows for this checkpoint; API checks follow.')
else:
    run('scripts/evaluate_multilingual.py', '--build-only', '--models', 'option2-encoder-v2')
if matching_index('translation-manifest.json', TRANSLATION_VERSION, ['translation-chunks.json','translation-vectors.npy']):
    print('Reusing attributed-English windows; integrity and vector checks follow.')
else:
    run('scripts/semantic_benchmark.py', 'build')
print('Local indexes ready. No hosted model call.')'''),
        nbf.v4.new_markdown_cell('''## Reproduce without overwriting the recorded research
A new directory stores this runtime's rankings, development selection and test
results. Original `research/semantic` files remain unchanged. Reuse is explicit;
if checkpoint fingerprints differ, choose a NEW directory below instead of
deleting or overwriting an existing experiment. Reuse the fixed provisional
judgments; do not silently revise them after viewing the test scores.
The retrievers run on CPU for comparability even if earlier encoder training
uses a Colab GPU. Numerical rankings may vary with runtime/dependency versions.'''),
        nbf.v4.new_code_cell('''# Version results when bundled artifacts belong to another checkpoint.
semantic_output = semantic_runtime_path(ROOT, checkpoint_hash)
if not (semantic_output/'pool.json').exists():
    run('scripts/semantic_benchmark.py', 'pool', '--output', str(semantic_output))
else:
    print('Reusing existing frozen runtime pool; no new question authorship claimed.')
if not (semantic_output/'results.json').exists():
    run('scripts/semantic_benchmark.py', 'evaluate', '--output', str(semantic_output))
else:
    print('Reusing completed runtime evaluation; verifying it below.')
run('scripts/semantic_benchmark.py', 'configure', '--output', str(semantic_output))
run('scripts/verify_semantic.py', '--results', str(semantic_output))
semantic = json.loads((semantic_output/'results.json').read_text(encoding='utf-8'))
print('Selected using development MRR only:', semantic['selection']['selected'])
for name, result in semantic['test'].items():
    print(name, result['metrics'])
print((semantic_output/'report.md').read_text(encoding='utf-8'))'''),
        nbf.v4.new_code_cell('''# Source-linked inference with the just-configured local index.
from app.option2_demo import AssignmentDemo
demo = AssignmentDemo(output)
response = demo.search('How can an appetite for possessions keep growing even after a person becomes rich?', passage_mode='bilingual')
print(response['warning'])
for hit in response['results'][:2]:
    print(hit['id'], hit['sanskrit'], hit['english'], hit['source_url'], sep='\\n')
print('Saved runtime artifacts:', semantic_output.relative_to(ROOT))
print('The web dashboard shows the recorded research/semantic experiment, not silently substituted runtime scores.')'''),
        nbf.v4.new_markdown_cell('''## Interpretation and handoff
Review missed positives, counterpositions and incomplete labels in the runtime
report. Better retrieval scores do not prove faithfulness of generated answers.
Mistral remains optional and unfine-tuned; this notebook does not start Ollama.
To reproduce frontend behavior, start the API and Vite using README instructions;
choose **English concepts · translation-assisted search**. Submit this notebook,
the source ZIP and the runtime report/verification together. Actual Colab
execution, independent human judgments and stronger Sanskrit-only semantic
alignment remain separate validation tasks.''')]

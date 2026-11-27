"""Generate the portable notebook from the actual CLI pipeline, optionally execute locally."""
import argparse
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    from notebook_support import setup_cell, execution_environment, save_executed
    nb.cells = [nbf.v4.new_markdown_cell('''# Crosslingual — Option 2 embedding fine-tuning
First upload and extract `Anany_Kulkarni_AI_ML_Assignment_Option2.zip` in Colab (for example to `/content/crosslingual`). A notebook alone does not contain the backend, scripts or data. The setup cell detects the extracted repository; set `PROJECT_ROOT` if more than one exists. Locally, run from the project or notebooks directory. Select a GPU runtime if available. Downloads require internet; no paid API is used. Existing complete checkpoints are reused explicitly. Partial runs are preserved and reported, never silently overwritten.

We compare BM25, pretrained embeddings, a trained projection, actual last-transformer-block fine-tuning, and RRF. Test questions are aligned translation proxies, not expert-reviewed research questions.'''),
    nbf.v4.new_code_cell('''# Colab: upload Anany_Kulkarni_AI_ML_Assignment_Option2.zip to /content, then run this cell.
# Local runs safely skip this step because the project is already available.
import zipfile
from pathlib import Path

zip_path = Path('/content/Anany_Kulkarni_AI_ML_Assignment_Option2.zip')
extract_path = Path('/content/crosslingual')

if zip_path.exists():
    print(f"Extracting {zip_path} to {extract_path}...")
    extract_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete!")
else:
    print("Upload Anany_Kulkarni_AI_ML_Assignment_Option2.zip to /content, then rerun this cell. Local runs can continue.")'''),
    nbf.v4.new_code_cell(setup_cell()),
    nbf.v4.new_code_cell('''# Validate every pinned file; the downloader fetches only missing files.
run('scripts/download_itihasa.py')
if not (ROOT/'data/option2/manifest.json').exists():
    run('scripts/option2.py', 'prepare')
manifest = json.loads((ROOT/'data/manifests/itihasa.json').read_text(encoding='utf-8'))
print({k: manifest[k] for k in ('source', 'revision', 'licence', 'licence_basis')})'''),
    nbf.v4.new_markdown_cell('''## Training
The projection comparator is trained first on 1,024 train/128 dev pairs. The encoder run uses exactly those same pairs and excludes the earlier 256 pilot query IDs from its 512-query evaluation. It trains only the last transformer block using symmetric InfoNCE and in-batch negatives; all other encoder layers remain frozen. Checkpoint selection uses validation MRR only.'''),
    nbf.v4.new_code_cell('''if not checkpoint_ready(ROOT/'storage/option2-run'):
    run('scripts/option2.py', 'train', '--device', device, '--download')
else:
    print('Reusing completed projection baseline')
output = ROOT/'storage/option2-encoder-v2'
if not checkpoint_ready(output):
    run('scripts/train_encoder.py', '--output', str(output), '--device', device, '--download')
else:
    print('Reusing completed encoder training; not retraining in this execution')
results = json.loads((output/'results.json').read_text(encoding='utf-8'))
print('Selected epoch:', results['selected_epoch'], 'weight change:', results['encoder_weight_change_l2'])
print(json.dumps(results['history'], indent=2))'''),
    nbf.v4.new_code_cell('''print('Queries:', results['evaluated_queries'], 'Candidates:', results['candidate_count'])
for name, value in results['results'].items():
    print(name, value['metrics'])
print('Script diagnostics:')
for name, value in results['script_diagnostics'].items():
    print(name, value['metrics'])
print('Limitations:', *results['limitations'], sep='\\n- ')'''),
    nbf.v4.new_code_cell('''os.environ['CROSSLINGUAL_ASSIGNMENT_RUN'] = str(output)
run('scripts/finalize_assignment.py')
sample = json.loads((ROOT/'research/option2-encoder/sample-output.json').read_text(encoding='utf-8'))
print('Query:', sample['query'])
for passage in sample['results'][:2]:
    print(passage['id'], passage['sanskrit'], passage['english'], passage['source_url'], sep='\\n')'''),
    nbf.v4.new_markdown_cell('''## Interpretation and submission
Read `research/option2-encoder/report.md` for actual results and failure analysis. A larger candidate pool makes the task harder; do not compare its scores directly with the 256-candidate pilot. The projection baseline outperformed last-block training in the recorded experiment. No significance claim is made. Optional local Ollama generation is demonstrated in the web app, not fine-tuned here. Submit the code ZIP, this notebook, report, sample outputs, and evaluation scripts. Checkpoints are optional and can be reproduced by rerunning the pipeline.''')]
    from semantic_notebook_cells import cells
    nb.cells.extend(cells())
    path = ROOT/'notebooks/option2_encoder_colab.ipynb'
    nbf.write(nb, path)
    if args.execute:
        from nbclient import NotebookClient
        execution_environment(ROOT)
        NotebookClient(nb, timeout=7200, resources={'metadata': {'path': str(ROOT)}}).execute()
        save_executed(nb, ROOT/'notebooks/option2_encoder_local_executed.ipynb', ROOT)
        print('Notebook execution completed; outputs saved.')
    nbf.validate(nb)
    print(path)


if __name__ == '__main__':
    main()

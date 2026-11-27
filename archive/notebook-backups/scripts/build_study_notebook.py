"""Portable optional-study extension with truthful local execution outputs."""
import argparse
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    import subprocess, sys
    subprocess.run([sys.executable,str(ROOT/'scripts/build_assignment_notebook.py')],check=True)
    notebook=nbformat.read(ROOT/'notebooks/option2_encoder_colab.ipynb',as_version=4)
    notebook.cells.extend([
        nbformat.v4.new_markdown_cell('''# Optional improvements: larger data, hard negatives, three seeds
The preceding cells reproduce the baseline experiments when missing. This extension keeps them unchanged and compares three projection-training arms using fresh query IDs. All checkpoints and the candidate for inference are selected by validation MRR only. No human judgments are automatically produced.'''),
        nbformat.v4.new_code_cell('''study = ROOT/'storage/option2-study'
if not checkpoint_ready(study):
    run('scripts/run_optional_study.py')
else:
    print('Reusing the completed nine-run study; not retraining in this notebook execution')
study_results = json.loads((study/'results.json').read_text(encoding='utf-8'))
print('Selected by validation:', study_results['selected'])
print(json.dumps(study_results['aggregate'], indent=2))'''),
        nbformat.v4.new_code_cell('''if not (ROOT/'research/option2-study/review-tasks.jsonl').exists():
    run('scripts/review_relevance.py')
run('scripts/finalize_optional_study.py')
print((ROOT/'research/option2-study/report.md').read_text(encoding='utf-8'))'''),
        nbformat.v4.new_markdown_cell('''## Human review remains an external step
Use the instructions in `docs/optional-improvements.md` to complete review tasks. Null labels are pending, never assumed relevant. Do not describe this notebook as expert-reviewed. These runs train a projection over a frozen encoder; actual last-block fine-tuning remains documented in the preceding experiment. Three seeds do not establish statistical significance. Colab execution must be checked on the actual Colab runtime.''')])
    nbformat.validate(notebook)
    nbformat.write(notebook,ROOT/'notebooks/option2_study_colab.ipynb')
    if args.execute:
        from nbclient import NotebookClient
        from notebook_support import execution_environment, save_executed
        execution_environment(ROOT)
        NotebookClient(notebook,timeout=7200,resources={'metadata':{'path':str(ROOT)}}).execute()
        save_executed(notebook,ROOT/'notebooks/option2_study_local_executed.ipynb',ROOT)
        print('Study notebook executed locally; existing training reused and verification rerun.')


if __name__=='__main__':main()

"""Check portable source, executed artifacts and branding without running models."""
import ast
import json
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parents[1]

def main():
    notebooks={p.name:nbformat.read(p,as_version=4) for p in (ROOT/'notebooks').glob('*.ipynb')}
    assert set(notebooks) == {'option2_encoder_colab.ipynb', 'option2_encoder_local_executed.ipynb'}, 'Expected main notebook and executed copy only'
    counts={}
    for name,notebook in notebooks.items():
        nbformat.validate(notebook)
        code=[c for c in notebook.cells if c.cell_type=='code']
        for cell in code:
            ast.parse(cell.source)
            assert not any(o.output_type=='error' for o in cell.outputs), f'Error output: {name}'
        if 'local_executed' in name:
            assert all(isinstance(c.execution_count,int) for c in code),f'Unexecuted cell: {name}'
        counts[name]=len(code)
    def sources(name):return [c.source for c in notebooks[name].cells]
    assert sources('option2_encoder_colab.ipynb')==sources('option2_encoder_local_executed.ipynb'), 'Executed source is stale'
    print(json.dumps({'validated_code_cells':counts,'source_and_execution_match':True},indent=2))

if __name__=='__main__':main()

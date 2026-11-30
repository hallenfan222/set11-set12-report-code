import argparse
import json
import shutil
from pathlib import Path

def prepare(cap, out):
    root = Path(__file__).resolve().parents[1]
    out.mkdir(parents=True, exist_ok=False)
    notebook = json.loads((root / 'set11_analysis.ipynb').read_text())
    code = ''.join(notebook['cells'][9]['source'])
    assert code.count('MAX_COMPONENTS = 8') == 1
    notebook['cells'][9]['source'] = code.replace('MAX_COMPONENTS = 8', f'MAX_COMPONENTS = {cap}').splitlines(True)
    for cell in notebook['cells']:
        cell['execution_count'] = None
        cell['outputs'] = []
    (out / 'set11_analysis.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    shutil.copytree(root / 'workflow', out / 'workflow', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(root / 'requirements.txt', out / 'requirements.txt')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cap', type=int, choices=[5, 8, 30])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    prepare(a.cap, a.out)

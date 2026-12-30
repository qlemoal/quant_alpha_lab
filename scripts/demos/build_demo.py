'''
BUILD THE DEMO: from a fresh clone to a working app, without any download.

    synthetic market ──> clean ──> universe ──> features ──> evaluate the example strategies ──> build the example books
      (seeded: the same prices on every machine)                 (the code and settings of each saved result.json)

    python scripts/demos/build_demo.py          # about 2 minutes on a laptop
    streamlit run app/dashboard.py

Git keeps the results as JSON but not the big .parquet files. This script makes the missing ones again.
What is already there is skipped, so a second run does nothing.
'''
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = 'SYNTH_NL'
DATA = ROOT / 'data' / 'clean' / 'equities' / 'US' / NAME / 'daily'
ENV = {**os.environ, 'PYTHONPATH': str(ROOT), 'QAL_DATASET_CONFIG': 'config/dataset_synthetic_nl.json'}


def run(what: str, *args: str) -> None:
    t = time.time()
    r = subprocess.run([sys.executable, '-W', 'ignore', *args], cwd=ROOT, env=ENV, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'[FAIL] {what}\n{(r.stdout + r.stderr)[-3000:]}')
    print(f'[PASS] {what} ({time.time() - t:.0f} s)', flush=True)


def lab(*args: str) -> list:
    return ['-m', 'src.lab.cli', *args, '--dataset', NAME]


def main() -> None:
    if not (DATA / 'features' / 'features.parquet').exists():
        run('synthetic market', 'scripts/demos/make_synthetic_market.py')
        run('02 clean prices', 'scripts/pipeline/02_etl_prices.py')
        run('02b universe', 'scripts/pipeline/02b_build_universe.py')
        run('03 features', 'scripts/pipeline/03_build_features.py')
    run('labels and risk model', *lab('prepare'))

    todo = [json.loads(f.read_text()) for f in sorted(DATA.glob('lab/evaluations/*/result.json')) if not (f.parent / 'returns.parquet').exists()]
    with ThreadPoolExecutor(3) as pool:                      # three at a time: each one needs about 1 GB of memory
        list(pool.map(lambda r: run(f'evaluate {r["name"]}', *lab('evaluate', r['name'], '--settings', json.dumps(r['settings']))), todo))

    for f in sorted(DATA.glob('lab/books/*/book.json')):
        if not (f.parent / 'returns.parquet').exists():
            b = json.loads(f.read_text())
            run(f'book {b["name"]}', *lab('savebook', b['name'], *(x for k, w in b['members'].items() for x in ('--part', f'{k}={w}'))))
    print('Ready:  streamlit run app/dashboard.py')


if __name__ == '__main__':
    main()

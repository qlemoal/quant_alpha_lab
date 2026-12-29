'''
The lab from a terminal. The app starts exactly these commands in the background, so an agent can do what you do.

    python -m src.lab.cli prepare   --dataset SYNTH_NL                              build the cache (once per dataset)
    python -m src.lab.cli test      max_return --dataset SYNTH_NL                   find bugs, no trial
    python -m src.lab.cli testfeature skew --dataset SYNTH_NL                       the same for custom_features/skew.py
    python -m src.lab.cli evaluate  max_return --dataset SYNTH_NL                   all the statistics, 1 trial
    python -m src.lab.cli addvalue  --book run:2026-12-08_nl --cand eval:ID         does it help the book?
    python -m src.lab.cli savebook  core --part run:2026-12-08_nl=0.8 --part eval:ID=0.2
    python -m src.lab.cli holdout   eval:ID                                         one look, written in the ledger
'''
import argparse
import json
import sys
import time

import polars as pl

from config.paths import ROOT
from src.lab.dataset import Dataset, read_json
from src.lab.features import FOLDER as FEATURES


def strategy_file(name: str):
    return ROOT / 'strategies' / f'{name}.py'


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='quant_alpha_lab: test, evaluate, add to a book')
    ap.add_argument('what', choices=['prepare', 'test', 'testfeature', 'evaluate', 'addvalue', 'savebook', 'holdout'])
    ap.add_argument('name', nargs='?', default='')
    ap.add_argument('--dataset', default='SYNTH_NL')
    ap.add_argument('--settings', default='{}', help='JSON: aum, trade_rate, target_vol, remove_styles')
    ap.add_argument('--book')
    ap.add_argument('--cand')
    ap.add_argument('--share', type=float)
    ap.add_argument('--part', action='append', default=[], help='source=share, repeat it')
    ap.add_argument('--out', help='write the answer as JSON in this file')
    a = ap.parse_args(argv)

    def log(*x):
        print(*x, flush=True)
    from src.lab import book, evaluate, sources
    sources.BUILD = True                                   # a job may compute a tick feature on all its files
    ds, st, ans = Dataset(a.dataset), json.loads(a.settings), {}
    if a.what in ('prepare', 'evaluate', 'addvalue', 'savebook', 'holdout'):
        t = time.time()
        ds.labels, ds.prices, ds.styles, ds.risk
        if time.time() - t > 5:
            log(f'dataset {a.dataset} loaded in {time.time() - t:.0f} s')
    if a.what in ('test', 'testfeature'):
        from src.lab import check
        see = lambda n, s: log(f'  [{s.upper()}] {n}')
        ans = check.run(ds, strategy_file(a.name), see) if a.what == 'test' else check.run_feature(ds, FEATURES / f'{a.name}.py', see)
        for c in ans['checks']:
            if c['status'] != 'pass':
                log(f'{c["name"]}: {c["text"]}' + (f' (line {c["line"]})' if c['line'] else ''))
    elif a.what == 'evaluate':
        ans = {'id': evaluate.evaluate(ds, strategy_file(a.name), st, log)}
        res = read_json(ds.lab / 'evaluations' / ans['id'] / 'result.json')
        for s, title, text in evaluate.verdict(res):
            log(f'  [{s.upper()}] {title}: {text}')
    elif a.what == 'addvalue':
        r = book.add_value(ds, a.book, a.cand, a.share, st, log)
        for s, title, text in book.verdict(r):
            log(f'  [{s.upper()}] {title}: {text}')
        ans = {'book': a.book, 'cand': a.cand}
    elif a.what == 'savebook':
        parts = {k: float(v) for k, v in (p.rsplit('=', 1) for p in a.part)}
        ans = {'name': book.save_book(ds, a.name, parts, settings=st, log=log)}
        log(f'book {a.name} saved')
    elif a.what == 'holdout':
        kind, name = a.name.split(':', 1)
        folder = ds.lab / ('evaluations' if kind == 'eval' else 'books') / name
        res = read_json(folder / ('result.json' if kind == 'eval' else 'book.json'))
        if res is None:
            raise SystemExit(f'{a.name} not found')
        s = pl.read_parquet(folder / 'scores.parquet') if kind == 'eval' else None
        ident = name if kind == 'eval' else f'{name}|{json.dumps(res["members"], sort_keys=True)}'
        ans = evaluate.open_holdout(ds, ident, pl.read_parquet(folder / 'weights.parquet'), res['settings'], s)
        evaluate.write_json(folder / 'holdout.json', ans)
        for ok, text in ans['checks']:
            log(f'  [{"PASS" if ok else "FAIL"}] {text}')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(evaluate._clean(ans), f)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        print(f'STOP: {e}', flush=True)
        sys.exit(2)

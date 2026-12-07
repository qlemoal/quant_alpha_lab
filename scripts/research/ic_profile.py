'''
===============================================
IC profile: shake one parameter, look at the IC
===============================================

QUESTION ANSWERED
    "Is this feature's IC a plateau or a spike when I change its window? At which horizon does it predict?"

    python scripts/research/ic_profile.py --date 2026-12-03 --tag factors --kind mom --windows 2 3 4 5 6 8 10 15 20
    python scripts/research/ic_profile.py --date 2026-12-03 --tag factors --kind mom --skip 21 --windows 126 189 252 315
    python scripts/research/ic_profile.py --date 2026-12-03 --tag factors --kind log_adv --windows 5 10 20 40 60 120

    --kind     mom, vol, log_adv or beta (the feature families of stage 03)
    --skip     for skip momentum: mom{w}_{skip}
    --method   transform of stage 04 (default zscore_tanh)

It reads the signals and labels of an existing run (its universe and its search period: dates <= train_end of 05),
rebuilds the feature for every window, and writes a PNG and a table in that run's signal_eval/profiles/.
It reads no holdout date. Looking is free; choosing a window from the picture is a trial (see the module header).
'''

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import polars as pl

from config.paths import get_paths, run_id_from_args
from src.evaluation.signals.profile import feature_name, ic_profile, plot_profile
from src.utils import console as out
from src.utils.console import num


def main(a) -> None:
    cfg = get_paths(run_id=run_id_from_args(a.date, a.tag))
    sel = json.loads((cfg.stage_dir('signal_eval') / 'selected_signals.json').read_text())
    horizons = sorted(json.loads((cfg.stage_dir('signals') / 'config.json').read_text())['horizons'])
    end = pl.lit(sel['train_end'][:10]).str.to_date('%Y-%m-%d')
    out.stage('IC', 'IC profile', 'Is the IC a plateau or a spike when the window changes?')
    out.info('feature', f'{a.kind}, windows {a.windows}' + (f', skip {a.skip}' if a.skip else '') + f', {a.method}')
    out.info('search period', f'up to {sel["train_end"][:10]} (no holdout date is read)')

    panel = pl.scan_parquet(cfg.stage_dir('signals') / 'signals.parquet').filter(pl.col('date') <= end).collect()
    ohlcv = pl.scan_parquet(cfg.ohlcv_file).filter(pl.col('date') <= end).collect()
    table = ic_profile(panel, ohlcv, a.kind, a.windows, horizons, a.method, a.skip)

    hs = table['horizon'].unique().sort().to_list()
    print()
    print(out.INDENT + f'{"window":>10s}' + ''.join(f'{f"IC {h}d":>16s}' for h in hs))
    for w in table['window'].unique().sort().to_list():
        cells = [table.filter((pl.col('window') == w) & (pl.col('horizon') == h)).row(0, named=True) for h in hs]
        print(out.INDENT + f'{feature_name(a.kind, w, a.skip):>10s}' +
              ''.join(f'{num(r["ic"], "+.3f"):>9s} (t{num(r["t"], "+.1f"):>5s})' for r in cells))
    out.note('t: studentized block bootstrap, all windows and horizons resampled on the same days')

    d = cfg.stage_dir('signal_eval') / 'profiles'
    d.mkdir(parents=True, exist_ok=True)
    stem = f'{a.kind}{"_skip" + str(a.skip) if a.skip else ""}_{a.method}'
    table.write_csv(d / f'{stem}.csv')
    plot_profile(table, d / f'{stem}.png', f'{a.kind} {a.method}' + (f', skip {a.skip}' if a.skip else '')
                 + f'  |  run {cfg.run_id}, search period to {sel["train_end"][:10]}')
    out.done({'plot': d / f'{stem}.png', 'table': d / f'{stem}.csv'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='IC of a feature for several windows and horizons')
    ap.add_argument('--date', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--kind', required=True, choices=['mom', 'vol', 'log_adv', 'beta'])
    ap.add_argument('--windows', type=int, nargs='+', required=True)
    ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--method', default='zscore_tanh')
    main(ap.parse_args())

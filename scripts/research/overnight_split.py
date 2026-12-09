'''
===========================================================
Overnight / intraday split: WHEN does each signal earn?
===========================================================

QUESTION ANSWERED
    "Does this signal earn its return during the day (open -> close) or at night (close -> next open)?"
    A signal that earns at night cannot be traded by a book that is flat every night.

    python scripts/research/overnight_split.py --date 2026-12-03 --tag factors
    python scripts/research/overnight_split.py --date 2026-12-03 --tag factors --horizons 1 5 20

THE SPLIT (simple returns of a buy-and-hold position, see add_intraday_split)

    ret{h} = intra{h} (h price moves open -> close) + night{h} (h price moves close -> next open)
    each move is divided by the entry price, so the parts add up exactly, for one stock AND for a book.

WHAT IS PRINTED, per signal and per horizon
    long-short return    weights w = sign * s / Σ|s| (1 long, 1 short, sign = economic prior), return = Σ w * ret.
                         Weights are held for the h days (no rebalancing inside).
                         Unlike the IC, this ADDS UP: total = intraday + overnight. Annualised: mean * 252 / h.
    % at night           overnight part / total. Only read it when the total is clearly above 0.

Search period only (dates <= train_end of 05). It reads no holdout date and changes nothing in the run.
On the SYNTHETIC market the open is built as 35% of the day's move, so every effect shows about 35% at night:
a check that the tool works, not a finding.
'''

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import polars as pl
from polars import col as c

from config.paths import get_paths, run_id_from_args
from src.features.returns import add_intraday_split
from src.signals.priors import prior_for
from src.utils import console as out
from src.utils.console import num


def long_short(df: pl.DataFrame, signal: str, sign: int, labels: list) -> dict:
    '''Mean over dates of the long-short book return on each label (1 long, 1 short).'''
    d = (df.drop_nulls([signal] + labels)
         .with_columns(((c(signal) - c(signal).mean().over('date')) * sign).alias('_s'))
         .with_columns((c('_s') / c('_s').abs().sum().over('date') * 2).alias('_w'))
         .group_by('date').agg([(c('_w') * c(l)).sum().alias(l) for l in labels]))
    return {l: d[l].mean() for l in labels}


def main(a) -> None:
    cfg = get_paths(run_id=run_id_from_args(a.date, a.tag))
    sel = json.loads((cfg.stage_dir('signal_eval') / 'selected_signals.json').read_text())
    end = pl.lit(sel['train_end'][:10]).str.to_date('%Y-%m-%d')
    out.stage('ON', 'Overnight / intraday split', 'When does each signal earn: in the day or at night?')
    out.info('search period', f'up to {sel["train_end"][:10]} (no holdout date is read)')

    panel = pl.read_parquet(cfg.stage_dir('signals') / 'signals.parquet')
    signals = [s for s in panel.columns if not s.startswith('fwdret') and s not in ('date', 'ticker')]
    panel = panel.select(['date', 'ticker'] + signals)
    prices = pl.scan_parquet(cfg.ohlcv_file).select(['date', 'ticker', 'close', 'open_adj'])
    lf = panel.lazy().join(prices, on=['date', 'ticker'], how='left')
    for h in a.horizons:
        lf = add_intraday_split(lf, h)
    df = lf.filter(c('date') <= end).collect()

    rows = []
    for h in a.horizons:
        print()
        print(out.INDENT + f'horizon {h} days  (long-short simple return, mean per day held x 252, %, prior sign applied)')
        print(out.INDENT + f'{"signal":>26s}{"total":>9s}{"intraday":>10s}{"overnight":>11s}{"% at night":>12s}')
        for s in signals:
            p = prior_for(s)
            r = long_short(df, s, p.sign if p else 1, [f'ret{h}', f'intra{h}', f'night{h}'])
            tot, day, night = (r[k] * 252 / h * 100 for k in (f'ret{h}', f'intra{h}', f'night{h}'))
            share = night / tot * 100 if abs(tot) > 1e-9 else float('nan')
            rows.append({'signal': s, 'horizon': h, 'total': tot, 'intraday': day, 'overnight': night, 'pct_night': share})
            print(out.INDENT + f'{s:>26s}{num(tot, "+.2f"):>9s}{num(day, "+.2f"):>10s}{num(night, "+.2f"):>11s}'
                  f'{num(share, ".0f"):>11s}%')
    out.note('total = intraday + overnight exactly. A % at night far from the rest means that signal lives at night.')

    d = cfg.stage_dir('signal_eval') / 'profiles'
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(d / 'overnight_split.csv')
    out.done({'table': d / 'overnight_split.csv'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Split each signal return into intraday and overnight parts')
    ap.add_argument('--date', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--horizons', type=int, nargs='+', default=[1, 20])
    main(ap.parse_args())

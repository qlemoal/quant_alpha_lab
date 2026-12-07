'''
GOAL: a signal can pass the luck test of stage 05 and still be fragile. Change ONE thing at a time and look at the IC.

    What is changed                      rule (aligned IC = IC x prior sign)      what a failure means
    -----------------------------------------------------------------------------------------------------------
    neighbour window (w x 0.6 ... 1.4)   each keeps >= 50% of the base IC         a lucky parameter (a spike)
    other transform (rank, tanh, clip)   each keeps >= 50% of the base IC         a few extreme stocks do the work
    signal 1 day older                   keeps >= 50% of the base IC              you must trade instantly to earn it
    first / second half of the dates     WARNING if not above 0 in both           it worked only once, or it has died
    liquid / illiquid half of the stocks WARNING if not above 0 in both           it lives only where trading is hard

        plateau (good)              spike (luck)
    IC     . o o o .            IC        o
         .           .               . .     . .
        3  4  5  6  7               3  4  5  6  7     window

READ IT WELL
    - A pass is weak evidence: mom5 and mom6 are almost the same column, so a lucky mom5 usually has lucky
      neighbours. The luck test is still stage 05. This one can only REJECT.
    - Why the halves only warn: the IC of half the data is noisy, and a liquidity signal has little spread left
      inside one liquidity half. As a hard rule they rejected log_adv20 on the synthetic market, a PLANTED effect.
    - 50% and 0 are conventions, not calibrated levels. Never pick the best neighbour: that is a new trial.
    - Only the search period is used (dates up to train_end of 05).

HORIZONS
    horizon_table tests every signal at every label horizon in ONE Romano-Wolf family (signals x horizons), so
    looking at 4 horizons is paid for. It uses the block length of the longest horizon (safe for the short ones).
'''

import re

import polars as pl

from src.evaluation.signals.bootstrap import bootstrap_test_table
from src.evaluation.signals.ic.core import compute_ic
from src.features.feature_pipeline import build_features
from src.signals.combine import make_signal
from src.signals.signal_pipeline import clean_features

MULTIPLIERS = (0.6, 0.8, 1.2, 1.4)
KEEP = 0.5
FAMILY_OF_PREFIX = {'mom': 'momentum', 'vol': 'volatility', 'log_adv': 'adv', 'beta': 'beta'}
OTHER_METHODS = {'rank': {}, 'zscore_tanh': {}, 'zscore_clip': {}}


def split_feature(feature: str) -> "tuple[str, int, int | None] | None":
    '''mom5 -> (mom, 5, None);  mom252_21 -> (mom, 252, 21);  a name without a window -> None.'''
    m = re.fullmatch(r'(mom|vol|log_adv|beta)(\d+)(?:_(\d+))?', feature)
    return (m[1], int(m[2]), int(m[3]) if m[3] else None) if m else None


def neighbours(feature: str) -> list:
    '''Names of the same feature with a nearby window. mom5 -> mom3, mom4, mom6, mom7. A skip stays fixed.'''
    parts = split_feature(feature)
    if parts is None:
        return []
    kind, w, skip = parts
    ws = sorted({max(2, round(w * m)) for m in MULTIPLIERS} - {w})
    return [f'{kind}{v}' if skip is None else f'{kind}{v}_{skip}' for v in ws if skip is None or v > skip]


def windows_for(features: list) -> dict:
    '''The `windows` argument of build_features that creates exactly these feature columns.'''
    out = {k: set() for k in ('beta', 'momentum', 'momentum_skip', 'volatility', 'adv')}
    for f in features:
        kind, w, skip = split_feature(f)
        out['momentum_skip' if skip is not None else FAMILY_OF_PREFIX[kind]].add(w if skip is None else (w, skip))
    return {k: sorted(v) for k, v in out.items()}


def mean_ic(df: pl.DataFrame, col: str, label: str) -> float:
    ic = compute_ic(df.lazy(), col, label).collect()['ic'].drop_nulls().drop_nans()
    return float(ic.mean()) if len(ic) else float('nan')


def judge(test: str, base: float, value: float) -> bool:
    '''Subsets (half of the data) must be above 0. A variant of the signal must keep half of the base IC.'''
    return bool(base > 0 and (value > 0 if test.startswith('half') else value >= KEEP * base))


def signal_verdicts(table: pl.DataFrame) -> dict:
    '''{signal: True if every variant test passed}. The half tests are warnings and do not count.'''
    out = {}
    for r in table.filter(~pl.col('test').str.starts_with('half')).iter_rows(named=True):
        out[r['signal']] = out.get(r['signal'], True) and r['passed']
    return out


def robustness_table(panel: pl.DataFrame, ohlcv: pl.DataFrame, specs: list, signs: dict, label: str,
                     min_tickers: int = 100) -> pl.DataFrame:
    '''
    panel: signals.parquet cut at train_end (date, ticker, signals, labels). It defines the universe.
    ohlcv: price table cut at train_end. specs: [(feature, method, params)] of the ADMITTED signals.
    Returns one row per (signal, test): signal, test, variant, ic (aligned), base_ic, passed.
    '''
    specs = [s for s in specs if split_feature(s[0])]                 # benchmarks have no window: skipped
    cols = sorted({n for f, _, _ in specs for n in [f] + neighbours(f)})
    made = build_features(ohlcv.lazy(), windows_for(cols), min_tickers).select(
        ['date', 'ticker', (pl.col('close_raw') * pl.col('volume')).alias('_dv')] + cols)
    df = clean_features(panel.lazy().join(made, on=['date', 'ticker'], how='left'), cols).sort(['ticker', 'date']).collect()
    dates = df['date'].unique().sort()
    mid = dates[len(dates) // 2]
    liquid = df['_dv'] > df.select(pl.col('_dv').median().over('date')).to_series()

    rows = []
    for feat, method, params in specs:
        name = f'{feat}_{method}'
        sg = float(signs[name])
        base = sg * mean_ic(df, name, label)

        def add(test, variant, frame, col):
            v = sg * mean_ic(frame, col, label)
            rows.append({'signal': name, 'test': test, 'variant': variant, 'ic': v, 'base_ic': base,
                         'passed': judge(test, base, v)})

        for n in neighbours(feat):
            add('window', n, make_signal(df.lazy(), n, method, **params).collect(), f'{n}_{method}')
        for m, kw in OTHER_METHODS.items():
            if m != method:
                add('transform', m, make_signal(df.select('date', 'ticker', feat, label).lazy(), feat, m, **kw).collect(),
                    f'{feat}_{m}')
        add('lag', '1 day older', df.with_columns(pl.col(name).shift(1).over('ticker').alias('_lag')), '_lag')
        add('half: dates', 'first half', df.filter(pl.col('date') < mid), name)
        add('half: dates', 'second half', df.filter(pl.col('date') >= mid), name)
        add('half: stocks', 'liquid half', df.filter(liquid), name)
        add('half: stocks', 'illiquid half', df.filter(~liquid), name)
    return pl.DataFrame(rows)


def horizon_table(panel: pl.DataFrame, signals: list, signs: dict, horizons: list, n_boot: int = 1000) -> pl.DataFrame:
    '''
    One row per (signal, horizon): ic (aligned), t, p_rw (Romano-Wolf over ALL signals x horizons).
    ic_per_day = ic / h: how much of the prediction you earn per day of holding. It shows the decay.
    '''
    ic_dated, sg = {}, {}
    for s in signals:
        for h in horizons:
            ic = compute_ic(panel.lazy(), s, f'fwdret{h}').collect()
            ic_dated[f'{s}|{h}'] = (ic['date'].to_list(), ic['ic'].to_numpy())
            sg[f'{s}|{h}'] = signs[s]
    boot = bootstrap_test_table(ic_dated, sg, max(horizons), n_boot=n_boot)
    rows = []
    for key, r in boot['signals'].items():
        s, h = key.split('|')
        ic = r['mean_ic'] * float(signs[s])
        rows.append({'signal': s, 'horizon': int(h), 'ic': ic, 'ic_per_day': ic / int(h), 't': r['t'], 'p_rw': r['p_rw']})
    return pl.DataFrame(rows).sort(['signal', 'horizon'])

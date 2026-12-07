'''
GOAL: see how the IC of a feature moves when you shake its parameter (the window) and the horizon.

        IC                                         plateau: a real effect changes slowly
         |        ┌───────────┐  ± 2 SE band       with its parameter
    0.03 |   o────o────o────o─o──o
         |  ╱      └───────────┘                   spike: one window high, its neighbours low
    0.00 |─o──────────────────────────── window    -> probably luck
         2  3  4  5  6  8  10  20

The standard errors come from the studentized block bootstrap of stage 05 (all windows resampled on the SAME
days, so the curves are comparable). Only the search period is used.

READ IT WELL
    - Neighbour windows are nearly the same column (corr about 0.9), so a lucky window has lucky neighbours.
      A spike is strong evidence of luck. A plateau is weak evidence of skill.
    - Picking the best window from the curve is a new trial: put that window in SIGNAL_SPECS and run 05.
'''

import re

import polars as pl

from src.evaluation.signals.bootstrap import bootstrap_test_table
from src.evaluation.signals.ic.core import compute_ic
from src.features.feature_pipeline import build_features
from src.signals.combine import make_signal
from src.signals.signal_pipeline import clean_features

KINDS = {'mom': 'momentum', 'vol': 'volatility', 'log_adv': 'adv', 'beta': 'beta'}


def feature_name(kind: str, window: int, skip: int = 0) -> str:
    return f'{kind}{window}' + (f'_{skip}' if skip else '')


def windows_for(kind: str, windows: list, skip: int = 0) -> dict:
    '''The `windows` argument of build_features that creates these feature columns.'''
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {list(KINDS)}, got {kind!r}')
    out = {k: [] for k in ('beta', 'momentum', 'momentum_skip', 'volatility', 'adv')}
    if kind == 'mom' and skip:
        out['momentum_skip'] = [(w, skip) for w in windows if w > skip]
    else:
        out[KINDS[kind]] = list(windows)
    return out


def ic_profile(panel: pl.DataFrame, ohlcv: pl.DataFrame, kind: str, windows: list, horizons: list,
               method: str = 'zscore_tanh', skip: int = 0, min_tickers: int = 100) -> pl.DataFrame:
    '''
    panel: signals.parquet of a run, cut at train_end (it gives the universe and the labels fwdret{h}).
    ohlcv: prices cut at the same date. Returns one row per (window, horizon): ic, se, t, p_rw (raw IC, not
    sign-aligned: a sign change across windows is information, for example reversal -> momentum at 1 month).
    '''
    names = [feature_name(kind, w, skip) for w in windows if not skip or w > skip]
    made = build_features(ohlcv.lazy(), windows_for(kind, windows, skip), min_tickers).select(['date', 'ticker'] + names)
    lf = clean_features(panel.lazy().join(made, on=['date', 'ticker'], how='left'), names)
    df = make_signal(lf, names, method).collect()
    ic = {}
    for n in names:
        for h in horizons:
            d = compute_ic(df.lazy(), f'{n}_{method}', f'fwdret{h}').collect()
            ic[f'{n}|{h}'] = (d['date'].to_list(), d['ic'].to_numpy())
    boot = bootstrap_test_table(ic, {k: None for k in ic}, max(horizons))          # two-sided: no prior here
    rows = []
    for key, r in boot['signals'].items():
        n, h = key.split('|')
        rows.append({'feature': n, 'window': int(re.match(r'\D+(\d+)', n)[1]), 'horizon': int(h),
                     'ic': r['mean_ic'], 'se': r['se'], 't': r['mean_ic'] / r['se'], 'p_rw': r['p_rw']})
    return pl.DataFrame(rows).sort(['horizon', 'window'])


def plot_profile(table: pl.DataFrame, path, title: str) -> None:
    '''IC against the window, one line per label horizon, with a +- 2 SE band.'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (h,), g in table.group_by(['horizon'], maintain_order=True):
        x, y, s = g['window'].to_numpy(), g['ic'].to_numpy(), g['se'].to_numpy()
        line, = ax.plot(x, y, marker='o', label=f'{h} days')
        ax.fill_between(x, y - 2 * s, y + 2 * s, color=line.get_color(), alpha=0.12)
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xscale('log')
    ax.set_xticks(sorted(table['window'].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel('window (days)')
    ax.set_ylabel('mean daily IC  (band: +- 2 bootstrap SE)')
    ax.legend(title='label horizon')
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

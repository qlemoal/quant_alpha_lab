'''
The TEST button: find the bugs of a strategy before you look at its performance.

    file loads -> prior written -> runs -> no future used -> enough coverage -> sane values -> not a copy
       |              |             |            |                 |               |              |
    line of the    FAMILY,       error with   truncation       stocks with      constant       rank correlation
    error          SIGN ...      your line    test, 3 cuts     a value          dates, ties    with the features

NOTHING HERE USES A RETURN. So you may test 100 times: it is not a trial. (That is the point of the page.)
The look-ahead test has one limit: it cannot see a file that you read yourself inside signal(). Connect the file on
the page Data and use d.source(...): then the lab controls the dates.
'''
import time
import traceback
from pathlib import Path

import numpy as np
import polars as pl

from src.lab.dataset import Dataset
from src.lab.panel import Panel
from src.portfolio.factors import STYLES
from src.signals.strategy import load_strategy, raw_signal

CUTS = (0.35, 0.65, 0.9)


class CheckFailed(Exception):
    pass


def user_error(e: Exception, path) -> tuple:
    '''(message, line number in the user file or None): the last frame inside the file, not our internals.'''
    if isinstance(e, SyntaxError):
        return f'{type(e).__name__}: {e.msg}', e.lineno
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if Path(f.filename) == Path(path)]
    text = e.args[0] if isinstance(e, KeyError) and e.args else e
    return f'{type(e).__name__}: {text}', (lines[-1] if lines else None)


def _same(full: pl.Series, part: pl.Series, tol=1e-9) -> np.ndarray:
    a, b = full.to_numpy(), part.to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    close = np.zeros(len(a), dtype=bool)
    close[ok] = np.abs(a[ok] - b[ok]) <= tol * (1 + np.abs(a[ok]))
    return close | (~np.isfinite(a) & ~np.isfinite(b))


def lookahead(ds: Dataset, panel: Panel, compute, full: pl.Series) -> None:
    '''Compute again with the data cut at three dates. A value that changes used the future.'''
    days = panel.keys['date'].unique().sort()
    for q in CUTS:
        cut = days[int(len(days) * q)]
        past = panel.keys['date'] <= cut
        bad = np.flatnonzero(~_same(full.filter(past), compute(ds.panel(until=cut))))
        if len(bad):
            r = panel.keys.filter(past).row(int(bad[0]), named=True)
            raise CheckFailed(f'The value of {r["ticker"]} on {r["date"]} changes when the data after {cut} are removed '
                              f'({len(bad):,} values change). So the code uses the future: look for shift(-k), a mean or a '
                              'rank over the WHOLE history of a stock, or a centred window.')


def run(ds: Dataset, path, progress=lambda *a: None) -> dict:
    '''{'ok', 'checks': [{name, status, text, line}], 'preview': {...}}. Never raises for an error of the user code.'''
    checks, t0 = [], time.time()

    def add(name, status, text, line=None):
        checks.append({'name': name, 'status': status, 'text': text, 'line': line})
        progress(name, status)

    def stop(name, e):
        text, line = (str(e), None) if isinstance(e, CheckFailed) else user_error(e, path)
        add(name, 'fail', text, line)
        return {'ok': False, 'checks': checks, 'preview': None, 'seconds': round(time.time() - t0, 1)}

    step = 'The file loads'
    try:
        m = load_strategy(path)
        add(step, 'pass', f'{"Model" if m.KIND == "model" else "Rule"} "{m.NAME}", version {m.CODE_HASH[:6]}')
        add('The prior is written', 'pass', f'{m.FAMILY}, ' + ('the prediction sets the direction' if m.KIND == 'model' else
            f'{"high" if m.SIGN > 0 else "low"} values should earn more'))
        step = 'No clash with a feature'
        panel = ds.panel()
        if m.NAME in panel.columns:
            raise CheckFailed(f'"{m.NAME}" is already the name of a feature. Rename the strategy.')

        step = 'It runs'
        t = time.time()
        if m.KIND == 'model':
            from src.lab.ml import dry_run, features_matrix
            X = features_matrix(panel, m.FEATURES)
            text = dry_run(m, X)
            cols = {f: pl.Series(X[:, i].astype(float)) for i, f in enumerate(m.FEATURES)}
            raw = None
        else:
            raw = raw_signal(panel, m)
            cols, text = {m.NAME: raw}, ''
            for g in grid(m):
                raw_signal(panel, m, g)
        add(step, 'pass', f'{panel.keys.height:,} values in {time.time() - t:.1f} s. {text}'.strip())

        step = 'No look at the future'
        if m.KIND == 'model':
            custom = [f for f in m.FEATURES if f in ds.custom[0]]
            for f in custom:
                lookahead(ds, panel, lambda p, f=f: p[f].s, panel[f].s)
            add(step, 'pass', 'Each year is predicted by a model fitted on earlier years only.'
                + (f' Custom features tested: {", ".join(custom)}.' if custom else ''))
        else:
            lookahead(ds, panel, lambda p: raw_signal(p, m), raw)
            add(step, 'pass', f'Same values when the later data are removed ({len(CUTS)} cut dates)')
    except Exception as e:                              # user code: every error becomes a line on the page
        return stop(step, e)

    inv = ds.labels['investable'] & (ds.labels['date'] >= ds.periods['first'])
    name, s = next(iter(cols.items()))
    if m.KIND == 'model':
        miss = {f: float(panel[f].s.filter(inv).is_null().mean()) for f in m.FEATURES}
        worst = max(miss, key=miss.get)
        add('Coverage', 'warn' if miss[worst] > 0.4 else 'pass', f'Feature with the most holes: {worst}, {miss[worst]:.0%} missing (set to the average rank)')
        s = panel[worst].s if raw is None else s
    df = panel.keys.with_columns(x=s.fill_nan(None)).filter(inv)
    per = (df.group_by('date').agg(pl.col('x').count().alias('n'), pl.len().alias('all'), pl.col('x').std().alias('sd'),
                                   pl.col('x').n_unique().alias('u')).sort('date'))
    live = per.filter(pl.col('n') > 0)
    if live.height == 0:
        return stop('Coverage', CheckFailed('Every value is missing. Check the window lengths and the divisions.'))
    if m.KIND != 'model':
        share = float((live['n'] / live['all']).mean())
        few = float((live['n'] < 50).mean())
        add('Coverage', 'fail' if few > 0.5 else 'warn' if share < 0.6 or few > 0.05 else 'pass',
            f'{share:.0%} of the stocks have a value, from {live["date"][0]}' + (f'. On {few:.0%} of the dates fewer than 50 stocks: no book.' if few else ''))
        flat = float(((live['sd'].fill_null(0) == 0)).mean())
        ties = float((1 - live['u'] / live['n']).clip(0, 1).mean())
        add('Values', 'fail' if flat > 0.5 else 'warn' if flat > 0.01 or ties > 0.5 else 'pass',
            f'{flat:.0%} of the dates have the same value for all stocks. {ties:.0%} of the values are ties.'
            + (' Many ties: the order of the stocks is then arbitrary.' if ties > 0.5 else ''))
        z = df.with_columns(((pl.col('x') - pl.col('x').mean().over('date')) / pl.col('x').std().over('date')).alias('z'))
        ext = float(z['z'].abs().max() or 0)
        add('Outliers', 'warn' if ext > 15 and m.TRANSFORM != 'rank' else 'pass',
            f'Largest value: {ext:.0f} standard deviations. The transform "{m.TRANSFORM}" limits its weight.')
    like = similar(ds, panel, s) if m.KIND != 'model' else []
    if like:
        n, r = like[0]
        add('Something new', 'warn' if abs(r) > 0.9 else 'pass',
            f'Closest feature: {n}, rank correlation {r:+.2f}.' + (' This is almost the same signal.' if abs(r) > 0.9 else ''))
    return {'ok': all(c['status'] != 'fail' for c in checks), 'checks': checks, 'seconds': round(time.time() - t0, 1),
            'preview': preview(df, per, like, name if m.KIND != 'model' else worst)}


def grid(m) -> list:
    '''Every combination of GRID except the default one: [{param: value}].'''
    import inspect
    from itertools import product
    if not m.GRID:
        return []
    default = {k: p.default for k, p in inspect.signature(m.signal).parameters.items() if p.default is not inspect.Parameter.empty}
    unknown = set(m.GRID) - set(default)
    if unknown:
        raise ValueError(f'GRID uses {sorted(unknown)}, but signal() has no such parameter with a default value')
    combos = [dict(zip(m.GRID, v)) for v in product(*m.GRID.values())]
    return [c for c in combos if {**default, **c} != default]


def similar(ds: Dataset, panel: Panel, s: pl.Series, top: int = 8) -> list:
    '''[(feature, mean cross-sectional rank correlation)], strongest first. On one date in 20.'''
    skip = {'open', 'high', 'low', 'close', 'open_adj', 'close_raw', 'mkt_logret', 'n_tickers'}
    feats = [c for c in panel._names if c not in skip and c not in STYLES and panel.lazy.collect_schema()[c].is_numeric()]
    days = panel.keys['date'].unique().sort()[::20]
    inv = ds.labels['investable']
    df = (panel.lazy.select(['date'] + feats).with_columns(x=pl.lit(s), ok=pl.lit(inv))
          .filter(pl.col('date').is_in(days.to_list()) & pl.col('ok') & pl.col('x').is_not_null())
          .group_by('date').agg([pl.corr('x', f, method='spearman').alias(f) for f in feats]).collect())
    r = {f: df[f].drop_nans().drop_nulls().mean() for f in feats}
    return sorted(((f, float(v)) for f, v in r.items() if v is not None), key=lambda t: -abs(t[1]))[:top]


def preview(df: pl.DataFrame, per: pl.DataFrame, like: list, name: str) -> dict:
    '''Small tables for the charts: distribution, coverage, three stocks, the two ends of the last date.'''
    x = df['x'].drop_nulls()
    lo, hi = float(x.quantile(0.005)), float(x.quantile(0.995))
    n, edges = np.histogram(x.to_numpy(), bins=50, range=(lo, hi) if hi > lo else (lo - 1, lo + 1))
    step = max(1, per.height // 300)
    full = df.group_by('ticker').agg(pl.col('x').count()).sort(['x', 'ticker'], descending=[True, False])['ticker'][:3].to_list()
    lines = {t: df.filter(pl.col('ticker') == t).sort('date').gather_every(step).select('date', 'x') for t in full}
    last = df.filter(pl.col('x').is_not_null() & (pl.col('date') == df.filter(pl.col('x').is_not_null())['date'].max())).sort('x')
    return {'name': name, 'hist': {'x': ((edges[1:] + edges[:-1]) / 2).tolist(), 'n': n.tolist()},
            'coverage': {'date': per['date'].cast(pl.Utf8).gather_every(step).to_list(), 'n': per['n'].gather_every(step).to_list(),
                         'all': per['all'].gather_every(step).to_list()},
            'stocks': {t: {'date': g['date'].cast(pl.Utf8).to_list(), 'x': g['x'].to_list()} for t, g in lines.items()},
            'last': {'date': str(last['date'][0]), 'low': last.head(5).select('ticker', 'x').rows(), 'high': last.tail(5).select('ticker', 'x').rows()[::-1]},
            'similar': like}


def run_feature(ds: Dataset, path, progress=lambda *a: None) -> dict:
    '''The same test for a file of custom_features/. One preview per column.'''
    from src.lab.features import custom_features, load_feature
    ds.custom = custom_features(Path(path).parent)              # the file as it is now, with its neighbours
    checks, t0, step = [], time.time(), 'The file loads'

    def add(name, status, text, line=None):
        checks.append({'name': name, 'status': status, 'text': text, 'line': line})
        progress(name, status)
    views = {}
    try:
        m = load_feature(path)
        add(step, 'pass', f'Columns: {", ".join(m.COLUMNS)}')
        if m.SOURCE:
            from src.lab import sources
            step = 'daily(t) runs on some days'
            some = [r for r in sources.try_sample(m) if r[2] is not None]
            if not some:
                raise CheckFailed('daily(t) returned no value on 5 days spread over the history')
            add(step, 'pass', '. '.join(f'{t} on {d}: {x:.4g}' for t, d, x in some[:3]))
            step, t = 'Every day of the source', time.time()
            df = sources.daily(m, print)
            add(step, 'pass', f'{df.height:,} values, {df["ticker"].n_unique()} stocks, {df["date"].min()} to {df["date"].max()}, {time.time() - t:.0f} s')
        step, panel = 'No clash with a feature', ds.panel()
        clash = [c for c in m.COLUMNS if c in panel._names or (c in ds.custom[1] and ds.custom[1][c].NAME != m.NAME)]
        if clash:
            raise CheckFailed(f'{", ".join(clash)} already exists. Rename the file.')
        for c in m.COLUMNS:
            step = f'{c}: it runs'
            t = time.time()
            s = panel[c].s
            add(step, 'pass', f'{s.is_not_null().mean():.0%} of the rows have a value, {time.time() - t:.1f} s')
            step = f'{c}: no look at the future'
            lookahead(ds, panel, lambda p, c=c: p[c].s, s)
            add(step, 'pass', f'Same values when the later data are removed ({len(CUTS)} cut dates)')
            df = panel.keys.with_columns(x=s).filter(ds.labels['investable'])
            per = df.group_by('date').agg(pl.col('x').count().alias('n'), pl.len().alias('all')).sort('date')
            if df['x'].null_count() == df.height:
                raise CheckFailed('Every value is missing.')
            like = similar(ds, panel, s)
            r = like[0] if like else ('nothing', 0.0)
            add(f'{c}: something new', 'warn' if abs(r[1]) > 0.9 else 'pass', f'Closest feature: {r[0]}, rank correlation {r[1]:+.2f}')
            views[c] = preview(df, per, like, c)
    except Exception as e:
        text, line = (str(e), None) if isinstance(e, CheckFailed) else user_error(e, path)
        add(step, 'fail', text, line)
    return {'ok': all(c['status'] != 'fail' for c in checks), 'checks': checks, 'seconds': round(time.time() - t0, 1), 'views': views}

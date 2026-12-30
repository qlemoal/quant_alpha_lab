'''
Does the strategy help a book I already have? The question that a multi-strategy fund asks.

A strategy with Sharpe 0.6 can be worth more than one with Sharpe 1.2, if it earns at other times than the book.

    BOOK (what you have)  ─────────────┐        share a of the risk to the candidate, 1 - a to the book
                                       ├──> positions are ADDED, opposite trades cancel, scaled to the same
    CANDIDATE (what you test)  ────────┘    volatility ──> backtest again with costs ──> compare with the book alone

    Rule of thumb, two books with Sharpe S_b, S_c and correlation r:   the candidate helps if  S_c > r x S_b

A source of positions is written  kind:name
    run:2026-12-08_nl      the weights of a pipeline run (stage 08)
    eval:max_return__ab12  one evaluated strategy
    book:core              a book saved here: {source: share of risk}

THREE HONEST NUMBERS FOR "DOES THE SHARPE GO UP?"
    gain            Sharpe(blend) - Sharpe(book), at the chosen share
    its range       paired block bootstrap: the SAME days are drawn for both, so the common noise cancels
    cross-fitted    choose the best share on one half of the history, measure the gain on the other half, both ways.
                    The best share of the full history always looks good on the full history.
'''
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.evaluation.portfolio.attribution import factor_regression
from src.evaluation.signals.bootstrap import (bootstrap_test_table, politis_white_block_length,
                                              stationary_bootstrap_indices)
from src.lab import ledger
from src.lab.dataset import H, Dataset, read_json
from src.lab.evaluate import SETTINGS, YEAR, _ic, _labelled, _sharpe, before, capacity, configs, pnl_report, write_json
from src.portfolio.weights_backtest import net_returns, simulate

SHARES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]


# =============================================================================
# 1. POSITIONS
# =============================================================================

def sources(ds: Dataset) -> dict:
    '''{source: label} of everything that has positions. A strategy with several evaluations shows the version and the date.'''
    out = {f'book:{f.parent.name}': f'Book · {f.parent.name}' for f in sorted(ds.lab.glob('books/*/book.json'))}
    evals = [f for f in sorted(ds.lab.glob('evaluations/*/result.json'), key=lambda f: -f.stat().st_mtime) if not f.parent.name.startswith('tmp_')]
    names = [f.parent.name.split('__')[0] for f in evals]
    for f, n in zip(evals, names):
        more = f' (version {f.parent.name.split("__")[1][:6]}, {datetime.fromtimestamp(f.stat().st_mtime):%d %b %H:%M})' if names.count(n) > 1 else ''
        out[f'eval:{f.parent.name}'] = f'Strategy · {n}{more}'
    for f in sorted(ds.runs.glob('*/weights/weights.parquet'), reverse=True):
        out[f'run:{f.parents[1].name}'] = f'Pipeline run · {f.parents[1].name}'
    return out


def members(ds: Dataset, src: str) -> dict:
    '''{basic source: share}. A book is opened into its members, so a book of books is flat.'''
    kind, name = src.split(':', 1)
    return dict(read_json(ds.lab / 'books' / name / 'book.json')['members']) if kind == 'book' else {src: 1.0}


def _positions(ds: Dataset, src: str) -> np.ndarray:
    '''
    (rebalance dates, stocks) weights of a basic source, scaled to 10% predicted volatility. NaN before its start.
    A date without a target keeps the last one, like the backtest.
    '''
    kind, name = src.split(':', 1)
    f = (ds.runs / name / 'weights' if kind == 'run' else ds.lab / 'evaluations' / name) / 'weights.parquet'
    if not f.exists():
        raise ValueError(f'{src} has no weights any more ({f.name} is missing)')
    w = pl.read_parquet(f, columns=['date', 'ticker', 'weight']).with_columns(pl.col('date').cast(pl.Utf8))
    row, col = {d: i for i, d in enumerate(ds.rebalance_dates)}, {t: i for i, t in enumerate(ds.prices.tickers)}
    W = np.full((len(row), len(col)), np.nan)
    known = w.filter(pl.col('date').is_in(list(row)) & pl.col('ticker').is_in(list(col)))
    if known.height == 0:
        raise ValueError(f'{src} has no weight on the rebalance dates of {ds.name}')
    r, c = np.array([row[d] for d in known['date']]), np.array([col[t] for t in known['ticker']])
    seen = np.unique(r)
    W[seen] = 0.0
    W[r, c] = known['weight'].to_numpy()
    for i in range(seen[0] + 1, len(W)):
        if np.isnan(W[i, 0]):
            W[i] = W[i - 1]
    return _scale(ds, W, 0.10, None)


def _vols(ds: Dataset, W: np.ndarray) -> np.ndarray:
    '''Predicted annual volatility of every row of W.'''
    out = np.full(len(W), np.nan)
    for i, d in enumerate(ds.rebalance_dates):
        if np.isfinite(W[i, 0]):
            out[i] = _exposure(ds, d, W[i])[1]
    return out


def _exposure(ds: Dataset, d: str, w: np.ndarray):
    who, vol, L, _ = ds.risk.raw(d)
    col = _columns(ds)[who]
    x = w[col] * vol
    f = L.T @ x
    resid = x ** 2 * (1 - (L ** 2).sum(1))
    return (x, f, L), float(np.sqrt(max(f @ f + resid.sum(), 0.0)))


def _columns(ds: Dataset) -> np.ndarray:
    '''Position in the price panel of each stock of the risk model.'''
    if not hasattr(ds, '_risk_cols'):
        ds._risk_cols = np.searchsorted(ds.prices.tickers, ds.risk.tickers)
    return ds._risk_cols


def _scale(ds: Dataset, W: np.ndarray, target: float, cap: "float | None") -> np.ndarray:
    v = _vols(ds, W)
    k = np.divide(target, v, out=np.zeros_like(v), where=v > 0)
    k = np.where(np.isfinite(v), k, np.nan)
    W = W * k[:, None]
    if cap:
        g = np.abs(W).sum(1)
        W = W * np.minimum(1.0, np.divide(cap, g, out=np.ones_like(g), where=g > 0))[:, None]
    return W


def blend(ds: Dataset, parts: dict, settings: dict) -> np.ndarray:
    '''Add the positions of the sources, share x (book at 10% volatility), then the volatility target and the gross cap.'''
    total = sum(parts.values())
    W = sum(_cache(ds, s) * (a / total) for s, a in parts.items() if a > 0)
    return _scale(ds, W, settings['target_vol'], configs(settings)[0]['max_gross_leverage'])


def _cache(ds: Dataset, src: str) -> np.ndarray:
    store = ds.__dict__.setdefault('_positions', {})
    if src not in store:
        store[src] = _positions(ds, src)
    return store[src]


def to_long(ds: Dataset, W: np.ndarray) -> pl.DataFrame:
    '''The long table that simulate() reads. A stock that leaves the book gets an explicit 0.'''
    ok = np.isfinite(W[:, 0])
    used = (np.nan_to_num(W) != 0).any(0)
    r, c = np.nonzero(ok[:, None] & used[None, :])
    days = pl.Series(ds.rebalance_dates).str.to_date('%Y-%m-%d')
    return pl.DataFrame({'date': days.gather(r), 'ticker': ds.prices.tickers[c], 'weight': W[r, c]})


def _net(ret: pl.DataFrame) -> np.ndarray:
    return net_returns(ret['gross_ret'].to_numpy(), ret['cost'].to_numpy())


# =============================================================================
# 2. THE ADDED VALUE
# =============================================================================

def add_value(ds: Dataset, book: str, cand: str, share: "float | None" = None, settings: "dict | None" = None, log=print) -> dict:
    '''Compare the book alone and the book + candidate, on the dates both exist, search period only.'''
    st = {**SETTINGS, **(settings or {})}
    B, C = members(ds, book), members(ds, cand)
    if set(C) <= set(B):
        raise ValueError(f'{cand} is already in {book}')
    end, back = ds.periods['holdout_start'], configs(st)[1]
    ident = f'{"+".join(f"{k}@{v:.3f}" for k, v in sorted(B.items()))}|{cand}'
    ledger.write(ds.lab, 'blend', [ident], book=book, cand=cand)
    tried = len({r['id'] for r in ledger.read(ds.lab) if r['what'] == 'blend' and r.get('book') == book})

    def mixed(a):
        p = {k: v * (1 - a) for k, v in B.items()}
        for k, v in C.items():
            p[k] = p.get(k, 0.0) + v * a
        return p
    log('[1/4] Backtest the book, the candidate and the mixes')
    first = max(int(np.flatnonzero(np.isfinite(_cache(ds, s)[:, 0]))[0]) for s in {**B, **C})
    if ds.rebalance_dates[first] >= str(end):
        raise ValueError('the book and the candidate have no common date before the holdout')
    sims, W = {}, {}

    def run(a):
        if a not in sims:
            w = blend(ds, mixed(a), st)
            w[:first] = np.nan
            W[a] = w
            r, t = simulate(to_long(ds, w), ds.prices, back)
            sims[a] = (before(r, end), before(t, end, 'entry_date'))
        return sims[a]
    for a in SHARES:
        run(a)
    net = {a: _net(run(a)[0]) for a in SHARES}
    n = len(net[0.0])
    if n < 250:
        raise ValueError(f'only {n} common days before the holdout: too short to compare')
    curve = [{'share': a, 'sharpe': _sharpe(net[a]), 'ret_ann': float(net[a].mean() * YEAR), 'cost_ann': float(run(a)[0]['cost'].sum() / n * YEAR)}
             for a in SHARES]
    inside = [a for a in SHARES if a < 1]
    best = max(inside, key=lambda a: _sharpe(net[a]))
    if share is None:
        # half of the best share in the past: the best one is always too optimistic
        share = min(SHARES[1:], key=lambda a: abs(a - best / 2)) if best > 0 else 0.10
    share = round(float(share), 3)
    net[share] = _net(run(share)[0])

    log('[2/4] Is the gain real? Paired block bootstrap')
    x, y, c = net[0.0], net[share], net[1.0]
    block = max(politis_white_block_length(v) for v in (x, y))
    idx = stationary_bootstrap_indices(n, block, 1000)
    sr = lambda v: v.mean(-1) / v.std(-1, ddof=1) * np.sqrt(YEAR)
    gain, draws = sr(y) - sr(x), sr(y[idx]) - sr(x[idx])
    p = float((1 + (draws - gain >= gain).sum()) / (len(draws) + 1))
    h, e = np.histogram(draws, bins=40)
    half, cross = n // 2, []
    for fit, test in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
        a = max(inside, key=lambda k: _sharpe(net[k][fit]))
        cross.append({'share': a, 'gain': _sharpe(net[a][test]) - _sharpe(net[0.0][test])})

    log('[3/4] Is it a different bet? Correlation, alpha, drawdowns, positions')
    days = pd.to_datetime(run(0.0)[0]['date'].to_numpy())
    F = ds.styles.reindex(days)
    mkt = run(0.0)[0]['market_ret'].to_numpy()
    corr = float(np.corrcoef(x, c)[0, 1])
    bad = x <= np.quantile(x, 0.1)
    roll = pd.Series(x, days).rolling(126).corr(pd.Series(c, days))
    reb = [i for i, d in enumerate(ds.rebalance_dates) if i >= first and d < str(end)]
    wb, wc, wm = W[0.0][reb], W[1.0][reb], W[share][reb]
    pos = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(wb, wc) if a.std() > 0 and b.std() > 0]
    turn = {a: float(run(a)[1]['turnover'].sum() / n * YEAR) for a in (0.0, share, 1.0)}
    risk = []
    for i in reb[::4]:                                        # predicted risk of the candidate part inside the mix
        (xm, fm, L), vm = _exposure(ds, ds.rebalance_dates[i], W[share][i])
        (xc, fc, _), vc = _exposure(ds, ds.rebalance_dates[i], W[1.0][i])
        if vm > 0 and vc > 0:
            (xb, fb, _), vb = _exposure(ds, ds.rebalance_dates[i], W[0.0][i])
            part = share * (fc @ fc + (xc ** 2 * (1 - (L ** 2).sum(1))).sum()) + (1 - share) * (fc @ fb + (xc * xb * (1 - (L ** 2).sum(1))).sum())
            tot = share * part + (1 - share) * ((1 - share) * vb ** 2 + share * (fc @ fb + (xc * xb * (1 - (L ** 2).sum(1))).sum()))
            risk.append(share * part / tot if tot > 0 else np.nan)

    names = {'book': (0.0, x), 'candidate': (1.0, c), 'mix': (share, y)}
    rep = {k: pnl_report(ds, *run(a)) for k, (a, _) in names.items()}
    extra = _ic_after_book(ds, cand, W[0.0])

    log('[4/4] Save')
    out = {'book': book, 'cand': cand, 'members': B, 'share': share, 'best_share': best, 'settings': st,
           'when': datetime.now().isoformat(timespec='seconds'), 'tried': tried, 'days': n,
           'start': str(days[0].date()), 'end': str(days[-1].date()), 'curve': curve,
           'gain': {'value': float(gain), 'lo': float(np.quantile(draws, 0.025)), 'hi': float(np.quantile(draws, 0.975)), 'p': p,
                    'p_all': min(1.0, p * tried), 'draws': {'x': ((e[1:] + e[:-1]) / 2).tolist(), 'n': h.tolist()}},
           'cross': cross, 'corr': {'daily': corr, 'weekly': _weekly_corr(x, c), 'book_bad_days': float(np.corrcoef(x[bad], c[bad])[0, 1]),
                                    'positions': float(np.mean(pos)) if pos else None,
                                    'roll': {'date': [str(d.date()) for d in roll.index[125::5]], 'y': roll.to_numpy()[125::5].tolist()}},
           'bad_days': {'book': float(x[bad].mean()), 'cand': float(c[bad].mean())},
           'needed': corr * _sharpe(x),
           'alpha_book': factor_regression(c, {'book': x}),
           'alpha_all': factor_regression(c, {'book': x, 'market': mkt, **{k: F[k].to_numpy() for k in F.columns}}),
           'ic_after_book': extra, 'risk_share': float(np.nanmean(risk)) if risk else None, 'turnover': turn,
           'cost_saved': float(((1 - share) * run(0.0)[0]['cost'].sum() + share * run(1.0)[0]['cost'].sum() - run(share)[0]['cost'].sum()) / n * YEAR),
           'reports': rep, 'returns': {'date': [str(d.date()) for d in days], **{k: v.tolist() for k, (_, v) in names.items()}}}
    f = ds.lab / 'added_value' / f'{book}__{cand}.json'.replace(':', '-')
    f.parent.mkdir(parents=True, exist_ok=True)
    write_json(f, out)
    return read_json(f)


def _weekly_corr(x, c) -> float:
    k = len(x) // 5 * 5
    return float(np.corrcoef(x[:k].reshape(-1, 5).sum(1), c[:k].reshape(-1, 5).sum(1))[0, 1])


def _ic_after_book(ds: Dataset, cand: str, WB: np.ndarray) -> "dict | None":
    '''IC of the part of the candidate score that the positions of the book do not explain (regression per date).'''
    kind, name = cand.split(':', 1)
    f = ds.lab / 'evaluations' / name / 'scores.parquet'
    if kind != 'eval' or not f.exists():
        return None
    s = _labelled(ds, pl.read_parquet(f))
    book = to_long(ds, WB).rename({'weight': 'b'})
    d = s.join(book, on=['date', 'ticker'], how='inner')
    if d.height == 0:
        return None
    g = lambda c: pl.col(c) - pl.col(c).mean().over('date')
    d = d.with_columns(g('score').alias('s'), g('b').alias('b'))
    d = d.with_columns((pl.col('s') - pl.col('b') * ((pl.col('s') * pl.col('b')).sum().over('date') / (pl.col('b') ** 2).sum().over('date'))).alias('left'))
    a, b = _ic(d), _ic(d.drop('score').rename({'left': 'score'}))
    if b.height < 30:
        return None
    # weekly dates: the 20-day labels overlap 4 times, so the block is at least 4 weeks
    t = bootstrap_test_table({'x': (b['date'].to_list(), b['ic'].to_numpy())}, {'x': 1}, H // 5)['signals']['x']
    return {'before': float(a['ic'].mean()), 'after': t['mean_ic'], 'se': t['se'], 'p': t['p_single']}


def verdict(r: dict) -> list:
    g, a = r['gain'], r['alpha_book']
    lo = min(c['gain'] for c in r['cross'])
    base, mix = r['reports']['book']['metrics'], r['reports']['mix']['metrics']
    sc = r['reports']['candidate']['metrics']['sharpe'] or 0
    return [
        ('pass' if g['value'] > 0 else 'fail', 'The Sharpe goes up', f'{base["sharpe"]:+.2f} -> {mix["sharpe"]:+.2f} with {r["share"]:.0%} of the risk'),
        ('pass' if g['p_all'] < 0.05 else 'warn' if g['p_all'] < 0.2 else 'fail', 'The gain is not luck',
         f'gain {g["value"]:+.2f}, 95% range {g["lo"]:+.2f} to {g["hi"]:+.2f}, p = {g["p_all"]:.3f} after {r["tried"]} candidate(s) tried on this book'),
        ('pass' if lo > 0 else 'warn', 'It holds out of sample', 'share chosen on one half, gain on the other: ' + ' and '.join(f'{c["gain"]:+.2f}' for c in r['cross'])),
        ('pass' if sc > r['needed'] else 'warn' if g['value'] > 0 and r['cost_saved'] > 0 else 'fail', 'Worth its correlation',
         f'Sharpe {sc:+.2f}, needed {r["needed"]:+.2f} (= correlation {r["corr"]["daily"]:+.2f} x Sharpe of the book)'
         + (f'. The gain then comes from trades that cancel: {r["cost_saved"]:+.1%} a year' if sc <= r['needed'] and g['value'] > 0 and r['cost_saved'] > 0 else '')),
        ('pass' if (a.get('alpha_t') or 0) > 2 else 'warn', 'Something the book does not have',
         f'alpha {a.get("alpha_ann") or 0:+.1%} a year after the book, t = {a.get("alpha_t") or 0:.1f} (want above 2)'),
        ('pass' if (mix['max_drawdown'] or 0) >= (base['max_drawdown'] or 0) - 0.005 else 'warn', 'The drawdown does not grow',
         f'{base["max_drawdown"]:.1%} -> {mix["max_drawdown"]:.1%} at the same target volatility'),
    ]


# =============================================================================
# 3. SAVED BOOKS
# =============================================================================

def save_book(ds: Dataset, name: str, parts: dict, note: str = '', settings: "dict | None" = None, log=print) -> str:
    '''Save or change a book. Every earlier composition stays in book.json (history).'''
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', name or ''):
        raise ValueError('a book name has letters, digits and _ only, and starts with a letter')
    flat = {}
    for s, a in parts.items():
        for k, v in members(ds, s).items():
            flat[k] = flat.get(k, 0.0) + v * a
    total = sum(flat.values())
    if total <= 0:
        raise ValueError('the shares must add up to more than 0')
    flat = {k: round(v / total, 6) for k, v in flat.items() if v > 0}
    st = {**SETTINGS, **(settings or {})}
    seen = [r for r in ledger.read(ds.lab) if r['what'] == 'blend' and {r.get('book'), r.get('cand')} == set(parts)]
    if len(flat) > 1 and not seen:                       # "add a strategy" has counted its own mix already
        ledger.write(ds.lab, 'book', ['+'.join(f'{k}@{v:.3f}' for k, v in sorted(flat.items()))], name=name)
    log('[1/3] Add the positions of the members, scale to the target volatility')
    folder = ds.lab / 'books' / name
    old = read_json(folder / 'book.json', {})
    W = blend(ds, flat, st)
    folder.mkdir(parents=True, exist_ok=True)
    to_long(ds, W).write_parquet(folder / 'weights.parquet')
    end = ds.periods['holdout_start']
    log('[2/3] Backtest the sum, with costs')
    r, t = simulate(to_long(ds, W), ds.prices, configs(st)[1])
    r, t = before(r, end), before(t, end, 'entry_date')
    r.write_parquet(folder / 'returns.parquet')
    rep = pnl_report(ds, r, t)
    rep['capacity'] = capacity(ds, to_long(ds, W), configs(st)[1], end)
    log('[3/3] Backtest each member alone, to see who brings what')
    if len(flat) > 1:                                    # each member alone, on the days of the book, with the same vol target and gross cap
        solo = {}
        for s in flat:
            q, _ = simulate(to_long(ds, blend(ds, {s: 1.0}, st)), ds.prices, configs(st)[1])
            solo[s] = pd.Series(_net(q), index=pd.to_datetime(q['date'].to_numpy()))
        R = pd.DataFrame(solo).reindex(pd.to_datetime(r['date'].to_numpy())).fillna(0.0)
        C, share = R.corr().to_numpy(), np.array(list(flat.values()))
        part = share * (C @ share)                       # at equal volatility: share of the variance that each member brings
        rep['members'] = {'corr': C.tolist(), 'names': list(flat), 'sharpe': [_sharpe(R[s]) for s in flat],
                          'risk': (part / part.sum()).tolist(), 'bets': float(share.sum() ** 2 / part.sum())}
        R.rename_axis('date').reset_index().to_parquet(folder / 'members.parquet')
    else:
        (folder / 'members.parquet').unlink(missing_ok=True)
    now = datetime.now().isoformat(timespec='seconds')
    write_json(folder / 'book.json', {'name': name, 'members': flat, 'settings': st, 'when': now, 'report': rep,
                                      'history': old.get('history', []) + [{'when': now, 'members': flat, 'note': note}]})
    (folder / 'holdout.json').unlink(missing_ok=True)       # another composition: its holdout is not opened yet
    return name


def bets_text(bets: float, n: int) -> str:
    '''Members that move against each other give more than n bets: say it in words, a count above n reads as a bug.'''
    if bets > n:
        return f'{n} members, {n} independent bets. They even hedge each other: together they move less than {n} unrelated strategies'
    return f'{n} members count as {bets:.1f} independent bets'


def verdict_book(B: dict, trials: int) -> list:
    '''[(status, title, text)] for one book, alone.'''
    from src.lab.evaluate import deflated
    m, mm = B['report']['metrics'], B['report'].get('members')
    lo, hi = m.get('sharpe_ci95') or (None, None)
    dsr, x2 = deflated(B['report']['dsr'], trials), (m.get('sharpe_vs_cost_multiplier') or {}).get('2x') or 0
    out = [('pass' if (lo or 0) > 0 else 'fail', 'It earns after costs', f'Sharpe {m["sharpe"]:+.2f}, 95% range {lo or 0:+.2f} to {hi or 0:+.2f}'),
           ('pass' if dsr > 0.95 else 'warn', 'Better than the best luck', f'deflated Sharpe {dsr:.0%} after {trials} trials (want 95%)')]
    if mm:
        k = int(np.argmax(mm['sharpe']))
        out += [('pass' if m['sharpe'] > mm['sharpe'][k] else 'warn', 'Better than its best member',
                 f'book {m["sharpe"]:+.2f}, best member {mm["names"][k].split(":")[1].split("__")[0]} {mm["sharpe"][k]:+.2f}'),
                ('pass' if mm['bets'] > 0.6 * len(mm['names']) else 'warn', 'The members are different bets',
                 bets_text(mm['bets'], len(mm['names']))),
                ('pass' if max(mm['risk']) < 0.6 else 'warn', 'No member owns the risk',
                 f'largest share of the risk: {max(mm["risk"]):.0%}, {mm["names"][int(np.argmax(mm["risk"]))].split(":")[1].split("__")[0]}')]
    beta = m.get('market_beta') or 0
    return out + [('pass' if x2 > 0 else 'warn', 'It survives costs twice as high', f'Sharpe {x2:+.2f} at 2× costs'),
                  ('pass' if abs(beta) < 0.1 else 'warn', 'It does not ride the market', f'market beta {beta:+.2f} (a 1% market move changes the capital by {beta:+.2f}%)')]


def books(ds: Dataset) -> list:
    return [read_json(f) for f in sorted(ds.lab.glob('books/*/book.json')) if (f.parent / 'returns.parquet').exists()]

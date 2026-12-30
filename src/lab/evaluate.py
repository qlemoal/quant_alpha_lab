'''
Evaluate ONE strategy alone. Called by the app (button Evaluate) and by python -m src.lab.cli evaluate.

    strategy file ──> test (check.py) ──> TRIAL WRITTEN in the ledger ──> score ──> two families of statistics
                                                                            │
          A. DOES IT PREDICT?  (no portfolio, no cost)                      │      B. DOES IT EARN?  (stages 08 + 09)
          rank IC per date, 1 to 60 days                 <──────────────────┴──>   weights: neutral to beta, clusters, styles
          block bootstrap t, Romano-Wolf, all trials                               backtest: open prices, spread, impact, borrow
          deciles, years, liquidity groups, delay                                  Sharpe + bootstrap range, deflated Sharpe
          overfitting (PBO) over the GRID                                          factor alpha, capacity, regimes, drawdowns

THE ORDER MATTERS: the trial is written BEFORE the numbers exist. You cannot look and then "not count" it.
THE HOLDOUT: every number here stops before it. open_holdout() is the only door, and it writes in the ledger.
'''
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.evaluation.portfolio.attribution import factor_regression
from src.evaluation.signals.bootstrap import (bootstrap_test_table, politis_white_block_length,
                                              stationary_bootstrap_indices)
from src.evaluation.signals.dsr import deflated_sharpe, sharpe_stats
from src.evaluation.signals.ic.core import compute_ic
from src.lab import check, ledger
from src.lab.dataset import H, HORIZONS, Dataset, read_json, stage_config
from src.portfolio.factors import STYLES, styles_to_remove
from src.portfolio.weights_backtest import (add_holdout_looks, holdout_checks, net_returns, period_metrics, simulate)
from src.risk.weights_pipeline import construct_all
from src.signals.combine import make_signal
from src.signals.strategy import load_strategy, raw_signal
from src.validation.cpcv import probability_of_backtest_overfitting

YEAR = 252
N_BOOT = 1000
# What the user may change on the page. The defaults are the settings of stages 08 and 09.
SETTINGS = {'aum': 1e8, 'trade_rate': 0.25, 'target_vol': 0.10, 'remove_styles': 'unintended'}


def _clean(x):
    '''JSON-safe: numpy -> python, NaN and inf -> None, dates -> text.'''
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x if x is None or isinstance(x, str) else str(x)


def write_json(f: Path, content) -> None:
    f.write_text(json.dumps(_clean(content), indent=1))


# =============================================================================
# 1. THE SCORE
# =============================================================================

def score(ds: Dataset, m, raw: pl.Series, keys: pl.DataFrame) -> pl.DataFrame:
    '''raw -> investable stocks only -> TRANSFORM across the stocks of the date -> x SIGN. High score = buy.'''
    lf = keys.with_columns(x=raw).filter(ds.labels['investable']).lazy()
    if m.KIND == 'model':
        lf = lf.with_columns((pl.col('x').rank().over('date') / pl.col('x').count().over('date') - 0.5).alias('score'))
    else:
        lf = make_signal(lf, 'x', method=m.TRANSFORM, **m.PARAMS).with_columns((pl.col(f'x_{m.TRANSFORM}') * float(m.SIGN)).alias('score'))
    return (lf.select('ticker', 'date', pl.when(pl.col('score').is_finite()).then('score').cast(pl.Float32))
            .filter(pl.col('score').is_not_null()).collect())


def _labelled(ds: Dataset, s: pl.DataFrame) -> pl.DataFrame:
    '''Score + labels, search period only.'''
    return (s.join(ds.labels, on=['ticker', 'date'], how='left', maintain_order='left')
            .filter(pl.col('date') <= ds.periods['train_end']))


# =============================================================================
# 2. DOES IT PREDICT?
# =============================================================================

def _ic(df: pl.DataFrame, h: int = H) -> pl.DataFrame:
    return compute_ic(df.lazy(), 'score', f'fwdret{h}').collect().filter(pl.col('ic').is_finite())


def paper_returns(ds: Dataset, s: pl.DataFrame, lags=(0,)) -> dict:
    '''
    {lag: (T,) daily return} of the simplest book: weight = score - mean, 1 long and 1 short, all stocks, no cost,
    traded every day. lag = extra days between the signal and the trade. Same clock as the backtest:
    return open[k-1] -> open[k] uses the score of the close of day k - 2 - lag.
    '''
    p = ds.prices
    W = np.zeros(p.open.shape)
    r = np.searchsorted(p.dates, s['date'].to_numpy().astype('datetime64[D]'))
    c = np.searchsorted(p.tickers, s['ticker'].to_numpy().astype(str))
    W[r, c] = s['score'].to_numpy()
    held = np.zeros(p.open.shape, dtype=bool)
    held[r, c] = True
    n = held.sum(1, keepdims=True)
    W = np.where(held, W - W.sum(1, keepdims=True) / np.maximum(n, 1), 0.0)
    gross = np.abs(W).sum(1, keepdims=True)
    W = np.divide(2 * W, gross, out=np.zeros_like(W), where=gross > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ret = p.open[1:] / p.open[:-1] - 1.0
    ret = np.where(p.marked[1:] & p.marked[:-1] & np.isfinite(ret), ret, 0.0)
    ret = np.vstack([np.zeros(ret.shape[1]), ret])
    out = {}
    for lag in lags:
        d = 2 + lag
        f = np.full(len(p.dates), np.nan)
        f[d:] = (W[:-d] * ret[d:]).sum(1)
        f[d:][n[:-d, 0] < 50] = np.nan
        out[lag] = f
    return out


def predictive(ds: Dataset, scores: dict, main: str, n_trials: int) -> tuple:
    '''scores: {variant: score table}, the first is the strategy as written. Returns (statistics, daily IC table).'''
    ics = {k: _ic(_labelled(ds, s)) for k, s in scores.items()}
    dated = {k: (d['date'].to_list(), d['ic'].to_numpy()) for k, d in ics.items()}
    if len(dated[main][0]) < 100:
        raise ValueError('fewer than 100 dates with a rank IC in the search period: nothing can be tested')
    boot = bootstrap_test_table(dated, {k: 1 for k in dated}, H, n_boot=N_BOOT, keep_draws=True)
    b = boot['signals'][main]
    t = boot.pop('t_star')[:, list(dated).index(main)]
    n, e = np.histogram(t[np.isfinite(t)], bins=40)
    df = _labelled(ds, scores[main])

    decay = []
    for h in HORIZONS:
        d = _ic(df, h)['ic'].to_numpy()
        block = max(h, politis_white_block_length(d))
        idx = stationary_bootstrap_indices(len(d), block, 300)
        decay.append({'h': h, 'ic': float(d.mean()), 'se': float(d[idx].mean(1).std(ddof=1))})

    lab = f'fwdret{H}'
    ranked = df.filter(pl.col(lab).is_not_null()).with_columns(
        (pl.col(lab) - pl.col(lab).mean().over('date')).alias('ex'),
        ((pl.col('score').rank('ordinal').over('date') - 1) * 10 // pl.len().over('date') + 1).alias('decile'))
    dec = (ranked.group_by('date', 'decile').agg(pl.col('ex').mean()).group_by('decile').agg(pl.col('ex').mean()).sort('decile'))
    ic = ics[main].with_columns(pl.col('date').dt.year().alias('year'))
    by_year = ic.group_by('year').agg(pl.col('ic').mean(), pl.col('ic').count().alias('n')).sort('year')

    groups = {}
    for g, f in (('liquidity', 'log_adv60'), ('volatility', 'vol60')):
        col = ds.lf.select('ticker', 'date', pl.col(f).alias('g')).collect()
        d = df.join(col, on=['ticker', 'date'], how='left').filter(pl.col('g').is_not_null()).with_columns(
            ((pl.col('g').rank('ordinal').over('date') - 1) * 3 // pl.len().over('date')).alias('k'))
        groups[g] = [float(_ic(d.filter(pl.col('k') == k))['ic'].mean() or np.nan) for k in range(3)]

    lags = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 60]
    pr = paper_returns(ds, scores[main], lags)
    see = ds.prices.dates < np.datetime64(ds.periods['holdout_start'])
    delay = [{'lag': k, 'ret_ann': float(np.nanmean(pr[k][see]) * YEAR), 'sharpe': _sharpe(pr[k][see])} for k in lags]

    wide = scores[main].filter(pl.col('date') <= ds.periods['train_end'])
    lagged = {}
    for k in (1, 5, 20, 60):
        d = wide.with_columns(pl.col('score').shift(k).over('ticker').alias('old'))
        lagged[k] = float(compute_ic(d.lazy(), 'score', 'old').collect()['ic'].drop_nans().mean() or np.nan)

    out = {'mean_ic': b['mean_ic'], 'se': b['se'], 't': b['t'], 'p_single': b['p_single'], 'p_rw': b['p_rw'],
           'k': len(scores), 'n_trials': n_trials, 'block': boot['block_length'], 'n_dates': boot['n_dates'],
           'ir_ann': float(ic['ic'].mean() / ic['ic'].std() * np.sqrt(YEAR / H)), 'hit': float((ic['ic'] > 0).mean()),
           'luck': {'x': ((e[1:] + e[:-1]) / 2).tolist(), 'n': n.tolist()}, 'decay': decay,
           'deciles': (dec['ex'] * YEAR / H).to_list(), 'years': by_year.to_dicts(), 'groups': groups, 'delay': delay,
           'autocorr': lagged,
           'dsr_ic': {k: v for k, v in sharpe_stats(ic['ic'].to_numpy(), H).items()},
           'variants': [{'name': k, 'ic': boot['signals'][k]['mean_ic'], 'se': boot['signals'][k]['se'],
                         'p_rw': boot['signals'][k]['p_rw']} for k in dated] if len(scores) > 1 else []}
    if len(scores) >= 4:
        P = np.column_stack([paper_returns(ds, s)[0][see] for s in scores.values()])
        P = P[np.isfinite(P).all(1)]
        P = P[:len(P) // 10 * 10]
        r = probability_of_backtest_overfitting(P, 10)
        out['pbo'] = {'pbo': r['pbo'], 'n': P.shape[1], 'logits': r['logits'].tolist()}
    return out, ic.select('date', 'ic')


def adjusted_p(p_rw: float, k: int, trials: int) -> float:
    '''p_all of stage 05: the Romano-Wolf p-value x (all trials / the trials it already knows).'''
    return min(1.0, p_rw * max(trials, k) / k)


def deflated(stats: dict, trials: int) -> float:
    '''Deflated Sharpe from {sr, n, skew, kurt} and the number of trials.'''
    if stats.get('sr') is None or stats['n'] < 4:
        return float('nan')
    return deflated_sharpe(stats['sr'], stats['n'], stats['skew'], stats['kurt'], trials, 1.0 / (stats['n'] - 1))


# =============================================================================
# 3. DOES IT EARN?
# =============================================================================

def _sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    return float(r.mean() / r.std(ddof=1) * np.sqrt(YEAR)) if len(r) > 20 and r.std() > 0 else float('nan')


def configs(settings: dict) -> tuple:
    port = {**stage_config('08_construct_weights', 'PORTFOLIO_CONFIG'), 'target_vol': settings['target_vol']}
    back = {**stage_config('09_run_backtest', 'BACKTEST_CONFIG'), 'aum': settings['aum'], 'trade_rate': settings['trade_rate']}
    return port, back


def make_weights(ds: Dataset, s: pl.DataFrame, families: list, settings: dict) -> tuple:
    '''Stage 08 on the score: (weights [date, ticker, weight ...], diagnostics, skipped dates).'''
    cfg, _ = configs(settings)
    want = pl.Series(ds.rebalance_dates).str.to_date('%Y-%m-%d')
    by = {}
    for (d,), g in s.filter(pl.col('date').is_in(want.to_list())).sort('date', 'ticker').partition_by(['date'], as_dict=True).items():
        by[d.isoformat()] = (g['ticker'].to_list(), g['score'].to_numpy().astype(float))
    rm = settings['remove_styles']
    remove = styles_to_remove(families) if rm == 'unintended' else [] if rm == 'none' else list(STYLES)
    w, diag, skipped = construct_all([d for d in ds.rebalance_dates if d in by], by, ds.risk, cfg, None,
                                     ds.by_date['beta'], {k: ds.by_date[k] for k in remove})
    return w, diag, skipped, remove


def before(df: pl.DataFrame, day, col: str = 'date') -> pl.DataFrame:
    return df.filter(pl.col(col) < day)


def pnl_report(ds: Dataset, returns: pl.DataFrame, trades: pl.DataFrame, own_style: "str | None" = None) -> dict:
    '''Every statistic of a book from its daily returns. returns and trades: already cut before the holdout.'''
    out = {'metrics': period_metrics(returns, trades)}
    gross, cost = returns['gross_ret'].to_numpy(), returns['cost'].to_numpy()
    net = net_returns(gross, cost)
    idx = pd.to_datetime(returns['date'].to_numpy())
    r = pd.Series(net, index=idx)
    draws = r.to_numpy()[stationary_bootstrap_indices(len(r), politis_white_block_length(net), N_BOOT)]
    sr = draws.mean(1) / draws.std(1, ddof=1) * np.sqrt(YEAR)
    n, e = np.histogram(sr, bins=40)
    out['sharpe_draws'] = {'x': ((e[1:] + e[:-1]) / 2).tolist(), 'n': n.tolist(), 'below_zero': float((sr <= 0).mean())}
    out['dsr'] = sharpe_stats(net)
    down = np.sqrt(np.mean(np.minimum(net, 0) ** 2))
    q = np.quantile(net, 0.05)
    out['tail'] = {'sortino': float(net.mean() / down * np.sqrt(YEAR)) if down > 0 else None, 'skew': out['dsr']['skew'],
                   'kurt': out['dsr']['kurt'], 'var95': float(q), 'es95': float(net[net <= q].mean()),
                   'worst_day': float(net.min()), 'best_day': float(net.max())}

    F = ds.styles.reindex(idx)
    mkt = returns['market_ret'].to_numpy()
    factors = {'market': mkt, **{k: F[k].to_numpy() for k in STYLES}}
    out['factors'] = factor_regression(net, factors)

    m = pd.Series(np.nan_to_num(mkt), index=idx)
    vol = m.rolling(60, min_periods=20).std().shift(1)
    cuts = vol.quantile([1 / 3, 2 / 3]).to_numpy()
    month = m.groupby([idx.year, idx.month]).transform('sum')
    regime = {'calm market': vol <= cuts[0], 'normal market': (vol > cuts[0]) & (vol <= cuts[1]), 'nervous market': vol > cuts[1],
              'market up months': month > 0, 'market down months': month <= 0}
    out['regimes'] = [{'name': k, 'days': int(v.sum()), 'ret_ann': float(r[v].mean() * YEAR), 'sharpe': _sharpe(r[v])} for k, v in regime.items()]
    out['years'] = [{'year': int(y), 'ret': float(np.prod(1 + g) - 1), 'sharpe': _sharpe(g), 'days': len(g)} for y, g in r.groupby(idx.year)]
    out['months'] = [{'year': int(y), 'month': int(k), 'ret': float(np.prod(1 + g) - 1)} for (y, k), g in r.groupby([idx.year, idx.month])]
    out['drawdowns'] = worst_drawdowns(r)
    yrs = len(net) / YEAR
    out['costs'] = {k: float(trades[f'cost_{k}'].sum() / yrs) for k in ('spread', 'impact', 'commission')}
    out['costs']['borrow'] = float(cost.sum() / yrs - sum(out['costs'].values()))
    return out


def worst_drawdowns(r: pd.Series, top: int = 5) -> list:
    '''The deepest falls: from the peak, to the bottom, to the recovery.'''
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax().clip(lower=1) - 1
    out, under = [], (dd < 0).to_numpy()
    edge = np.flatnonzero(np.diff(np.r_[0, under.astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        g = dd.iloc[a:b]
        out.append({'start': str(g.index[0].date()), 'bottom': str(g.idxmin().date()), 'depth': float(g.min()),
                    'end': str(dd.index[b].date()) if b < len(dd) else None, 'days': int(b - a)})
    return sorted(out, key=lambda d: d['depth'])[:top]


def capacity(ds: Dataset, w: pl.DataFrame, back: dict, end) -> list:
    out = []
    for aum in (1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 1e10):
        r, _ = simulate(w, ds.prices, {**back, 'aum': aum})
        r = before(r, end)
        net = net_returns(r['gross_ret'].to_numpy(), r['cost'].to_numpy())
        out.append({'aum': aum, 'sharpe': _sharpe(net), 'ret_ann': float(net.mean() * YEAR)})
    return out


# =============================================================================
# 4. ONE EVALUATION
# =============================================================================

def eval_id(name: str, code: str, settings: dict) -> str:
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:4]
    return f'{name}__{code[:6]}{h}'


def _code(ds: Dataset, m, panel) -> str:
    '''Hash of the strategy and of the custom features it used: an edited feature is a new trial too.'''
    used = sorted({mod.NAME + mod.CODE_HASH for c, mod in ds.custom[1].items() if c in panel._cols})
    return hashlib.sha256((m.CODE_HASH + ''.join(used)).encode()).hexdigest()[:12] if used else m.CODE_HASH


def evaluate(ds: Dataset, path, settings: "dict | None" = None, log=print) -> str:
    '''Run everything, save it in lab/evaluations/{id}/, return the id. Raises ValueError if the test fails.'''
    t0 = time.time()
    st = {**SETTINGS, **(settings or {})}
    st = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in st.items()}
    log('[1/5] Test the code')
    test = check.run(ds, path)
    if not test['ok']:
        bad = next(c for c in test['checks'] if c['status'] == 'fail')
        raise ValueError(f'the test found a bug, nothing was evaluated. {bad["name"]}: {bad["text"]}')

    m = load_strategy(path)
    panel, report = ds.panel(), None
    log('[2/5] Compute the score' + (' (one refit a year)' if m.KIND == 'model' else ''))
    if m.KIND == 'model':
        pred, report = _model(ds, m, panel, log)
        raws = {'as written': pred['x']}
    else:
        raws = {'as written': raw_signal(panel, m)}
        for g in check.grid(m):
            raws[', '.join(f'{k}={v}' for k, v in g.items())] = raw_signal(panel, m, g)
    code = _code(ds, m, panel)
    eid = eval_id(m.NAME, code, st)
    scores = {k: score(ds, m, r, panel.keys) for k, r in raws.items()}

    # The trial is written now, before any number that uses a return is computed.
    new = ledger.write(ds.lab, 'strategy', [eid], name=m.NAME)
    new += ledger.write(ds.lab, 'variant', [f'{m.NAME}|{code}|{k}' for k in list(scores)[1:]], name=m.NAME)
    trials = ledger.count(ds.lab, ds.runs)['trials']
    log(f'      {new} new trial(s) in the ledger, {trials} in total on {ds.name}')

    log('[3/5] Does it predict? Rank IC, block bootstrap, Romano-Wolf')
    pred_stats, ic = predictive(ds, scores, 'as written', trials)
    if report:
        report['versus_linear'] = _versus(ds, m, panel, pred, scores['as written'])

    log('[4/5] Does it earn? Weights and backtest')
    _, back = configs(st)
    # a model bets on every style it finds useful (same rule as walk_forward.py), a rule on its own family only
    families = list(STYLES) if m.KIND == 'model' else [m.FAMILY]
    w, diag, skipped, removed = make_weights(ds, scores['as written'], families, st)
    end = ds.periods['holdout_start']
    ret, trades = simulate(w, ds.prices, back)
    ret, trades = before(ret, end), before(trades, end, 'entry_date')
    pnl = pnl_report(ds, ret, trades)
    pnl['capacity'] = capacity(ds, w, back, end)
    d = before(diag, end)
    pnl['book'] = {'gross': float(d['gross'].mean()), 'names': float(d['n_tickers'].mean()), 'max_weight': float(d['max_weight'].max()),
                   'ex_ante_vol': float(d['ex_ante_vol'].mean()), 'capped': float(d['leverage_capped'].mean()), 'removed': removed,
                   'skipped': len(skipped)}

    log('[5/5] Save')
    out = ds.lab / 'evaluations' / eid
    tmp = out.with_name('tmp_' + eid)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    scores['as written'].write_parquet(tmp / 'scores.parquet')
    w.select('date', 'ticker', 'weight').write_parquet(tmp / 'weights.parquet')
    ret.write_parquet(tmp / 'returns.parquet')
    ic.write_parquet(tmp / 'ic.parquet')
    (tmp / 'code.py').write_text(Path(path).read_text())
    write_json(tmp / 'result.json', {
        'id': eid, 'name': m.NAME, 'kind': m.KIND, 'family': m.FAMILY, 'sign': m.SIGN, 'intuition': m.INTUITION,
        'reference': m.REFERENCE, 'transform': m.TRANSFORM, 'dataset': ds.name, 'settings': st, 'code_hash': code,
        'when': datetime.now().isoformat(timespec='seconds'), 'seconds': round(time.time() - t0, 1),
        'periods': ds.periods, 'trials': trials, 'predictive': pred_stats, 'pnl': pnl, 'model': report,
        'similar': test['preview']['similar'], 'tests': test['checks']})
    if (out / 'holdout.json').exists():                     # the same code again: the holdout stays opened
        shutil.copy(out / 'holdout.json', tmp / 'holdout.json')
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    log(f'Done in {time.time() - t0:.0f} s: {eid}')
    return eid


def _model(ds, m, panel, log):
    from src.lab.ml import walk_forward
    return walk_forward(ds, m, panel, log)


def _versus(ds, m, panel, pred, main) -> dict:
    '''Model against a linear regression on the same data: daily IC difference, block bootstrap.'''
    a, b = _ic(_labelled(ds, main)), _ic(_labelled(ds, score(ds, m, pred['linear'], panel.keys)))
    j = a.join(b, on='date', suffix='_lin')
    d = (j['ic'] - j['ic_lin']).to_numpy()
    r = bootstrap_test_table({'d': (j['date'].to_list(), d)}, {'d': 1}, H)['signals']['d'] if d.std() > 0 else {'mean_ic': 0, 'se': 0, 'p_single': 1}
    return {'ic': float(j['ic'].mean()), 'ic_linear': float(j['ic_lin'].mean()), 'gain': r['mean_ic'], 'se': r['se'], 'p': r['p_single']}


# =============================================================================
# 5. THE VERDICT AND THE HOLDOUT
# =============================================================================

def verdict(res: dict, trials: "int | None" = None) -> list:
    '''[(status, title, text)]. trials: the number of trials NOW, so an old result ages honestly.'''
    p, q = res['predictive'], res['pnl']
    m, trials = q['metrics'], trials or res['trials']
    p_all = adjusted_p(p['p_rw'], p['k'], trials)
    lo, hi = m.get('sharpe_ci95') or (float('nan'), float('nan'))
    dsr = deflated(q['dsr'], trials)
    good = sum(1 for y in p['years'] if (y['ic'] or 0) > 0)
    f = q['factors'] or {}
    x2 = (m.get('sharpe_vs_cost_multiplier') or {}).get('2x')
    out = [
        ('pass' if p['mean_ic'] > 0 else 'fail', 'The sign is right',
         f'mean IC {p["mean_ic"]:+.3f} in the direction you wrote before the test'),
        ('pass' if p_all < 0.05 else 'fail', 'It is not luck',
         f'p = {p_all:.3f} after {trials} trials on this dataset (limit 0.05; {p["p_rw"]:.3f} before the correction)'),
        ('pass' if (lo or 0) > 0 else 'fail', 'It earns after costs',
         f'Sharpe {m.get("sharpe") or 0:+.2f}, 95% range {lo:+.2f} to {hi:+.2f}'),
        ('pass' if dsr >= 0.95 else 'warn', 'Deflated Sharpe', f'{dsr:.0%} chance that the book beats the best of {trials} lucky books (want 95%)'),
        ('pass' if good >= 0.7 * len(p['years']) else 'warn', 'Stable over the years', f'IC positive in {good} of {len(p["years"])} years'),
        ('pass' if (f.get('alpha_t') or 0) > 2 else 'warn', 'More than known factors',
         f'alpha {f.get("alpha_ann") or 0:+.1%} a year after market and styles, t = {f.get("alpha_t") or 0:.1f} (want above 2)'),
        ('pass' if (x2 or 0) > 0 else 'warn', 'Survives higher costs', f'Sharpe {x2 or 0:+.2f} if every cost is twice as high'),
        ('pass' if abs(m.get('market_beta') or 0) < 0.1 else 'warn', 'Market neutral', f'beta {m.get("market_beta") or 0:+.2f} (want within 0.1 of zero)'),
    ]
    if 'pbo' in p:
        b = p['pbo']['pbo']
        out.append(('pass' if b < 0.2 else 'warn' if b < 0.5 else 'fail', 'Not overfitted to its GRID',
                    f'the best setting of one half falls below the median in the other half {b:.0%} of the time (want below 20%)'))
    if (res.get('model') or {}).get('versus_linear'):
        v = res['model']['versus_linear']
        out.append(('pass' if v['p'] < 0.05 else 'warn', 'The model beats a straight line',
                    f'IC {v["ic"]:+.3f} against {v["ic_linear"]:+.3f} for a linear regression, p = {v["p"]:.2f}'))
    return out


def open_holdout(ds: Dataset, ident: str, weights: pl.DataFrame, settings: dict, scores: "pl.DataFrame | None" = None) -> dict:
    '''The one look at the locked period. The look is written in the ledger BEFORE the numbers are computed.'''
    ledger.write(ds.lab, 'holdout', [ident])
    looks = max(1, ledger.count(ds.lab, ds.runs)['looks'])
    start = ds.periods['holdout_start']
    ret, trades = simulate(weights, ds.prices, configs(settings)[1])
    ret, trades = ret.filter(pl.col('date') >= start), trades.filter(pl.col('entry_date') >= start)
    m = period_metrics(ret, trades)
    add_holdout_looks(m, looks)
    out = {'when': datetime.now().isoformat(timespec='seconds'), 'looks': looks, 'metrics': m, 'checks': holdout_checks(m),
           'returns': {'date': ret['date'].cast(pl.Utf8).to_list(),
                       'net': net_returns(ret['gross_ret'].to_numpy(), ret['cost'].to_numpy()).tolist()}}
    if scores is not None:
        d = scores.join(ds.labels, on=['ticker', 'date'], how='left').filter(pl.col('date') >= start)
        out['ic'] = float(_ic(d)['ic'].mean() or np.nan)
    return _clean(out)


def evaluations(lab: Path) -> list:
    '''Every saved result, newest first. A fresh git clone has result.json but not the big files: such a result is left out.'''
    rows = [read_json(f) for f in Path(lab).glob('evaluations/*/result.json')
            if not f.parent.name.startswith('tmp_') and (f.parent / 'returns.parquet').exists()]
    return sorted(rows, key=lambda r: r['when'], reverse=True)

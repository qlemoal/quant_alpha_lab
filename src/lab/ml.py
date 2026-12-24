'''
Machine learning, made honest and readable. The user writes FEATURES and model(). This file does the rest.

EVERY YEAR IS PREDICTED BY A MODEL THAT NEVER SAW IT
        fit on the past                         gap   predict
        |============================|........|.2019.|
        |====================================|........|.2020.|          gap = 37 dates: no label of the past
        |============================================|........|.2021.|  reaches into the predicted year

INPUT AND TARGET
    input    each feature as its rank among the stocks of the date, from -1 to +1. A missing value is 0 (average).
             Ranks: outliers and changes of scale over the years cannot disturb the fit.
    target   the rank of the 20-day return of the stock on that date, from -0.5 to +0.5: the market is removed.

WHICH ESTIMATOR, when model() returns a list (simplest first)
    5 blocks of past dates, each one predicted by a fit on the others (purged and embargoed). Then the one-SE rule:
    the SIMPLEST estimator within one standard error of the best. Chosen again every CHOOSE_EVERY refits.

HOW THE BLACK BOX IS OPENED (on predicted years of the search period only)
    importance    shuffle one feature inside each date: how much IC is lost?
    shape         move one feature from -1 to +1, the others stay: what does the prediction do?
    pair          the same with the two most important features together: do they interact?
    is it worth it?  a plain linear regression gets the same data and the same calendar. Difference of the two daily
                     ICs, block bootstrap. If the model does not beat it, the simple one is the better choice.
'''
import warnings

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression

from config.constants import EMBARGO_WINDOW, TRADING_DAYS
from src.models.elastic_net_combiner import build_cpcv_idx
from src.models.ml_signal import EVERY, N_BLOCKS, daily_ic

MIN_YEARS = 3.0
CHOOSE_EVERY = 4


def candidates(m) -> list:
    out = m.model()
    out = list(out) if isinstance(out, (list, tuple)) else [out]
    for e in out:
        if not (hasattr(e, 'fit') and hasattr(e, 'predict')):
            raise ValueError(f'model() must return scikit-learn estimators (with fit and predict), got {type(e).__name__}')
    return out


def features_matrix(panel, features) -> np.ndarray:
    '''(rows, features) float32, each column a cross-sectional rank in [-1, 1], missing = 0.'''
    return np.column_stack([panel[f].cs_rank().fill(0.0).to_numpy().astype(np.float32) for f in features])


def label_of(m) -> int:
    from src.lab.dataset import H, HORIZONS
    h = m.HORIZON or H
    if h not in HORIZONS:
        raise ValueError(f'HORIZON must be one of {HORIZONS}, not {h}')
    return h


def _fit(est, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        return clone(est).fit(X, y)


def dry_run(m, X) -> str:
    '''Fit every estimator on 2000 rows with a random target: finds the bugs, says nothing about performance.'''
    label_of(m)
    rng = np.random.default_rng(0)
    rows = rng.choice(len(X), min(2000, len(X)), replace=False)
    for e in candidates(m):
        p = np.asarray(_fit(e, X[rows], rng.random(len(rows)) - 0.5).predict(X[rows]))
        if p.shape != (len(rows),) or not np.isfinite(p).all():
            raise ValueError(f'{type(e).__name__}.predict must return one finite number per row, got shape {p.shape}')
    return f'{len(m.FEATURES)} features, {len(candidates(m))} estimator(s) to choose from'


def _choose(ests, X, y, dates, horizon) -> tuple:
    if len(ests) == 1:
        return 0, []
    purge = horizon + 1
    folds = build_cpcv_idx(dates, np.unique(dates), N_BLOCKS, 1, purge, purge + EMBARGO_WINDOW)
    rows = []
    for e in ests:
        ic = [daily_ic(dates[te], _fit(e, X[tr], y[tr]).predict(X[te]), y[te]).mean() for tr, te in folds]
        rows.append((float(np.mean(ic)), float(np.std(ic, ddof=1) / np.sqrt(len(ic)))))
    best = max(rows, key=lambda r: r[0])
    return next(i for i, r in enumerate(rows) if r[0] >= best[0] - best[1]), rows


def _shuffled(x: np.ndarray, dates: np.ndarray, rng) -> np.ndarray:
    '''x permuted inside each date (dates sorted).'''
    return x[np.lexsort((rng.random(len(x)), dates))]


def walk_forward(ds, m, panel, log=print) -> tuple:
    '''
    (DataFrame [ticker, date, x, linear], report). x is null on the dates before the first predicted year.
    The report uses only predicted dates up to train_end: nothing from the holdout.
    '''
    h, feats = label_of(m), list(m.FEATURES)
    lab = ds.labels
    X = features_matrix(panel, feats)
    inv = lab['investable'].to_numpy()
    y = (lab.select(pl.when('investable').then(f'fwdret{h}').alias('r'), 'date')
         .select(((pl.col('r').rank().over('date') - 1) / (pl.col('r').count().over('date') - 1).clip(lower_bound=1) - 0.5))
         .to_series().cast(pl.Float64).to_numpy())
    dates = lab['date'].to_numpy().astype('datetime64[D]')
    order = np.lexsort((lab['ticker'].to_numpy().astype(str), dates))           # date, then ticker: folds need sorted dates
    order = order[inv[order]]
    X, y, dates = X[order], y[order], dates[order]
    days = np.unique(dates)
    years = days.astype('datetime64[Y]').astype(int) + 1970
    gap = (h + 1) + EMBARGO_WINDOW
    test_years = [int(v) for v in np.unique(years) if (years < v).sum() - gap >= MIN_YEARS * TRADING_DAYS]
    if not test_years:
        raise ValueError(f'the history is too short: {MIN_YEARS:g} years of past are needed before the first predicted year')

    pred, lin = np.full(len(y), np.nan), np.full(len(y), np.nan)
    end = np.datetime64(ds.periods['train_end'])
    ests, chosen, scores = candidates(m), 0, []
    rows, lost, last = [], [], None
    rng = np.random.default_rng(0)
    for k, v in enumerate(test_years):
        first = int(np.argmax(years == v))
        cut = days[first - gap]
        train = np.isin(dates, days[days <= cut][::EVERY]) & np.isfinite(y)
        test = (dates >= days[first]) & (dates <= days[years == v][-1])
        if k % CHOOSE_EVERY == 0:
            chosen, scores = _choose(ests, X[train], y[train], dates[train], h)
        model = _fit(ests[chosen], X[train], y[train])
        pred[test] = model.predict(X[test])
        lin[test] = LinearRegression().fit(X[train], y[train]).predict(X[test])
        row = {'year': v, 'train_end': str(cut), 'train_rows': int(train.sum()), 'chosen': chosen, 'cv': scores}
        see = test & (dates <= end) & np.isfinite(y)
        if see.any():                                    # a year of the holdout leaves no trace in the report
            ic = daily_ic(dates[see], pred[see], y[see]).mean()
            row.update(ic=float(ic), ic_train=float(daily_ic(dates[train], model.predict(X[train]), y[train]).mean()),
                       ic_linear=float(daily_ic(dates[see], lin[see], y[see]).mean()))
            some = see & np.isin(dates, days[::EVERY])
            Xs, base = X[some], daily_ic(dates[some], pred[some], y[some]).mean()
            drop = []
            for j in range(len(feats)):
                Z = Xs.copy()
                Z[:, j] = _shuffled(Z[:, j], dates[some], rng)
                drop.append(float(base - daily_ic(dates[some], model.predict(Z), y[some]).mean()))
            lost.append(drop)
            last = (model, X[train])
            log(f'  {v}: fitted on data to {cut}, estimator {chosen + 1} of {len(ests)}')
        else:
            row = {'year': v, 'train_end': str(cut), 'chosen': chosen, 'locked': True}
            log(f'  {v}: holdout year, predicted and locked')
        rows.append(row)

    report = {'years': rows, 'estimators': [str(e).replace('\n', ' ') for e in ests], 'horizon': h, 'features': feats}
    if last:
        imp = np.array(lost)
        report['importance'] = sorted(({'feature': f, 'ic_lost': float(imp[:, j].mean()), 'by_year': imp[:, j].tolist()}
                                       for j, f in enumerate(feats)), key=lambda r: -r['ic_lost'])
        report.update(_shapes(last[0], last[1], feats, [r['feature'] for r in report['importance']], rng))
    out = lab.select('ticker', 'date')
    x, l = np.full(out.height, np.nan), np.full(out.height, np.nan)
    x[order], l[order] = pred, lin
    return out.with_columns(pl.Series('x', x).fill_nan(None), pl.Series('linear', l).fill_nan(None)), report


def _shapes(model, X, feats, ranked, rng) -> dict:
    '''Partial dependence of each feature, and of the two most important ones together. From the last refit.'''
    S = X[rng.choice(len(X), min(1500, len(X)), replace=False)]
    g, base = np.linspace(-1, 1, 11), float(model.predict(S).mean())

    def at(**values):
        Z = S.copy()
        for f, v in values.items():
            Z[:, feats.index(f)] = v
        return float(model.predict(Z).mean() - base)
    out = {'shape': {'x': g.tolist(), 'y': {f: [at(**{f: v}) for v in g] for f in ranked[:8]}}}
    if len(ranked) > 1:
        a, b = ranked[:2]
        q = np.linspace(-0.9, 0.9, 7)
        out['pair'] = {'a': a, 'b': b, 'x': q.tolist(), 'z': [[at(**{a: u, b: v}) for u in q] for v in q]}
    return out

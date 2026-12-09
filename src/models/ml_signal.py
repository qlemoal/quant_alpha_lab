'''
GOAL: one ML signal per model, in the style of Gu, Kelly and Xiu (2020): ALL the normalized signals go in,
one predicted return per stock and day comes out. Used by walk_forward.py --model ...

    every column of signals.parquet       target: rank of fwdret{h} across stocks that day, in [-0.5, +0.5]
    (mom*, vol*, log_adv* ... in [-1, 1])        (removes the market, robust to outliers, same goal as the IC)
                 │                                  │
                 └──────────> MODEL <───────────────┘
                                │
                  prediction ──> z-score across stocks ──> score (like the EN score: 07, 08, 09 as usual)

THE MODELS: a short ladder, from simple to flexible. The grid is fixed in advance and listed simplest first.

    model   what it can learn                               grid (simplest first)
    ols     a weighted sum of the signals                   none
    enet    the same, shrunk (some weights go to 0)          alpha 1e-3, 1e-4, 1e-5
    gbm     thresholds and interactions (boosted trees)      tree depth 2, 3, 4
    mlp     smooth non-linear shapes (small neural net)      weight decay 1e-2, 1e-3   (average of 3 seeds)

HOW THE GRID IS CHOSEN, inside the training window only (the test year is never seen):
    5 blocks of dates, each one is the validation block once; training dates whose label reaches into it are
    purged (plus the embargo). Score = mean daily rank IC on the validation block.
    One-SE rule: take the SIMPLEST setting whose score is within one standard error of the best one.

WHY ONE DATE IN FIVE FOR TRAINING
    With a 20-day label, neighbour dates have almost the same target (19 of 20 days shared). Using every 5th date
    loses little information and makes the fits 5 times faster.

WHAT IT CANNOT DO
    Find what is not in the inputs: it sees only the columns of signals.parquet. To give it more features, add
    them to SIGNAL_SPECS of stage 04 and make a new base run.
'''

import warnings

import numpy as np
import polars as pl
from polars import col as c
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor

from config.constants import EMBARGO_WINDOW
from src.models.elastic_net_combiner import build_cpcv_idx

MODELS = {
    'ols': [{}],
    'enet': [{'alpha': 1e-3}, {'alpha': 1e-4}, {'alpha': 1e-5}],
    'gbm': [{'max_depth': 2}, {'max_depth': 3}, {'max_depth': 4}],
    'mlp': [{'alpha': 1e-2}, {'alpha': 1e-3}],
}
EVERY = 5            # train on one date in EVERY
N_BLOCKS = 5         # validation blocks for the grid


def _make(name: str, params: dict) -> list:
    if name == 'ols':
        return [LinearRegression()]
    if name == 'enet':
        return [ElasticNet(l1_ratio=0.5, max_iter=5000, **params)]
    if name == 'gbm':
        return [HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, min_samples_leaf=1000,
                                              l2_regularization=1.0, random_state=0, **params)]
    if name == 'mlp':
        return [MLPRegressor(hidden_layer_sizes=(32, 16), learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                             random_state=s, **params) for s in range(3)]
    raise ValueError(f'unknown model {name!r}, choose from {list(MODELS)}')


def _fit(name, params, X, y) -> list:
    models = _make(name, params)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for m in models:
            m.fit(X, y)
    return models


def _predict(models, X) -> np.ndarray:
    return np.mean([m.predict(X) for m in models], axis=0)


def design(df: pl.DataFrame, signals: list, label: "str | None" = None):
    '''X (missing signal -> 0, the cross-sectional mean), and the rank target y in [-0.5, 0.5] if a label is given.'''
    X = df.select([c(s).fill_null(0.0).fill_nan(0.0) for s in signals]).to_numpy()
    if label is None:
        return X, None
    y = df.select(((c(label).rank().over('date') - 1) / (c(label).count().over('date') - 1).clip(lower_bound=1)
                   - 0.5)).to_series().to_numpy()
    return X, y


def daily_ic(dates: np.ndarray, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    '''Rank IC of each date (Spearman correlation across stocks).'''
    d = (pl.DataFrame({'date': dates, 'p': pred, 'y': y})
         .group_by('date').agg(pl.corr('p', 'y', method='spearman').alias('ic')))
    return d['ic'].drop_nans().drop_nulls().to_numpy()


def choose_params(name: str, X, y, dates: np.ndarray, horizon: int) -> "tuple[dict, list]":
    '''One-SE choice on purged validation blocks. Returns (params, [(params, mean IC, se)]).'''
    grid = MODELS[name]
    if len(grid) == 1:
        return grid[0], []
    purge = horizon + 1
    folds = build_cpcv_idx(dates, np.unique(dates), N_BLOCKS, 1, purge, purge + EMBARGO_WINDOW)
    rows = []
    for params in grid:
        scores = [daily_ic(dates[te], _predict(_fit(name, params, X[tr], y[tr]), X[te]), y[te]).mean() for tr, te in folds]
        rows.append((params, float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))))
    best = max(rows, key=lambda r: r[1])
    chosen = next(r for r in rows if r[1] >= best[1] - best[2])          # grid is simplest first
    return chosen[0], rows


def fit_and_score(name: str, train: pl.DataFrame, test: pl.DataFrame, signals: list, label: str, horizon: int
                  ) -> "tuple[pl.DataFrame, dict]":
    '''Choose the setting, fit on the training window, score the test year. Returns (scores, info for the log).'''
    keep = train['date'].unique().sort()[::EVERY]
    tr = train.filter(c('date').is_in(keep.to_list()) & c(label).is_not_null()).sort(['date', 'ticker'])
    X, y = design(tr, signals, label)
    dates = tr['date'].to_numpy()
    params, grid = choose_params(name, X, y, dates, horizon)
    models = _fit(name, params, X, y)
    Xt, _ = design(test, signals)
    scores = (test.select('date', 'ticker').with_columns(pl.Series('p', _predict(models, Xt)))
              .with_columns(((c('p') - c('p').mean().over('date')) / c('p').std().over('date')).fill_nan(0.0)
                            .fill_null(0.0).alias('combined_score')).select('date', 'ticker', 'combined_score'))
    return scores, {'params': params, 'grid': [{'params': p, 'cv_ic': m, 'se': s} for p, m, s in grid],
                    'n_train_rows': int(len(y))}

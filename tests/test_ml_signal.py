'''Tests for src/models/ml_signal.py: the trees see an interaction that a linear model cannot.'''

import datetime as dt

import numpy as np
import polars as pl

from src.models import ml_signal


def panel(n_dates=400, n_stocks=120, seed=0):
    rng = np.random.default_rng(seed)
    d0 = dt.date(2020, 1, 1)
    dates = pl.date_range(d0, d0 + dt.timedelta(days=n_dates - 1), eager=True).gather(np.repeat(np.arange(n_dates), n_stocks))
    a, b = rng.uniform(-1, 1, (2, n_dates * n_stocks))
    y = a * b + rng.normal(0, 1.0, n_dates * n_stocks)            # pure interaction: no linear part
    return pl.DataFrame({'date': dates, 'ticker': np.tile([f'S{i}' for i in range(n_stocks)], n_dates),
                         'a': a, 'b': b, 'fwdret1': y})


def test_gbm_finds_an_interaction_that_ols_cannot():
    df = panel()
    train, test = df.filter(pl.col('date') < dt.date(2020, 10, 1)), df.filter(pl.col('date') >= dt.date(2020, 10, 1))
    ic = {}
    for m in ('ols', 'gbm'):
        s, info = ml_signal.fit_and_score(m, train, test, ['a', 'b'], 'fwdret1', 1)
        j = s.join(test, on=['date', 'ticker'])
        ic[m] = ml_signal.daily_ic(j['date'].to_numpy(), j['combined_score'].to_numpy(), j['fwdret1'].to_numpy()).mean()
        z = s.group_by('date').agg(pl.col('combined_score').mean().alias('m'), pl.col('combined_score').std().alias('s'))
        assert np.allclose(z['m'], 0, atol=1e-9) and np.allclose(z['s'], 1, atol=1e-6)     # a z-score each day
    assert ic['gbm'] > 0.1 and abs(ic['ols']) < 0.03
    assert info['params'] in ml_signal.MODELS['gbm'] and len(info['grid']) == 3

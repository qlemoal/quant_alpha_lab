'''
Tests for the factor removal (src/portfolio/factors.py) and the IC profile helpers.
'''

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from src.evaluation.portfolio.attribution import factor_regression
from src.evaluation.signals.profile import feature_name, windows_for
from src.portfolio.factors import STYLES, cluster_dummies, style_returns, styles_to_remove, zscore
from src.risk.weights_pipeline import build_weights


def test_profile_windows():
    assert windows_for('mom', [126, 252], skip=21)['momentum_skip'] == [(126, 21), (252, 21)]
    assert windows_for('log_adv', [5, 10])['adv'] == [5, 10] and feature_name('mom', 252, 21) == 'mom252_21'


def test_the_book_has_no_removed_exposure():
    rng = np.random.default_rng(0)
    n = 80
    clusters, style = rng.integers(0, 4, n), zscore(rng.normal(size=n))
    beta = rng.normal(1, 0.3, n)
    cfg = dict(base_gross=1.0, signal_method='proportional', max_cluster_multiple=2.0, cap_method='cap',
               target_vol=0.1, vol_method='scale', max_gross_leverage=4.0, beta_neutral=True)
    extra = np.vstack([style, cluster_dummies(clusters)])
    w = build_weights(rng.normal(size=n) + style, np.eye(n) * 0.09, clusters, cfg, beta, extra)['final']
    assert np.abs(w).sum() > 0.1
    assert extra @ w == pytest.approx(0, abs=1e-9)
    assert beta @ w == pytest.approx(0, abs=1e-9) and w.sum() == pytest.approx(0, abs=1e-9)
    only_style = build_weights(style, np.eye(n) * 0.09, np.full(n, -1), cfg, beta,
                               np.vstack([style, np.eye(n)]))       # everything removed: no book
    assert only_style is None


def test_only_unintended_styles_are_removed():
    assert 'momentum' not in styles_to_remove(['momentum']) and 'low_volatility' in styles_to_remove(['momentum'])


def test_factor_regression_recovers_loadings_and_adds_up():
    rng = np.random.default_rng(1)
    f = {'a': rng.normal(0, 0.01, 3000), 'b': rng.normal(0.001, 0.01, 3000)}
    y = 0.0005 + 0.5 * f['a'] - 0.3 * f['b'] + rng.normal(0, 0.002, 3000)
    r = factor_regression(y, f)
    assert r['loadings']['a']['beta'] == pytest.approx(0.5, abs=0.02)
    assert r['loadings']['b']['beta'] == pytest.approx(-0.3, abs=0.02)
    assert r['alpha_ann'] + sum(v['contribution_ann'] for v in r['loadings'].values()) == pytest.approx(y.mean() * 252)


def test_style_returns_use_the_exposure_two_rows_before():
    '''The exposure at row k is the return open[k] -> open[k+1]. Seen only 2 rows later, it predicts nothing.'''
    rng = np.random.default_rng(2)
    T, N = 400, 40
    ret = rng.normal(0, 0.01, (T, N))
    op = 100 * np.cumprod(1 + ret, axis=0)
    dates = np.datetime64('2020-01-01') + np.arange(T)
    tick = np.array([f'T{i:02d}' for i in range(N)])
    panel = SimpleNamespace(open=op, marked=np.ones((T, N), bool), dates=dates, tickers=tick)

    def feats(shift):
        x = np.zeros((T, N)); x[:T - shift] = ret[shift:]
        d = {f: x.T.ravel() for f, _ in STYLES.values()}
        return pl.DataFrame({'date': np.tile(dates, N), 'ticker': np.repeat(tick, T), **d})
    mom = lambda s: np.nanmean(style_returns(panel, feats(s))['momentum'])
    assert mom(2) > 0.005                 # exposure at row k-2 = the return of row k: the perfect factor
    assert abs(mom(1)) < 0.001            # exposure one row off: nothing

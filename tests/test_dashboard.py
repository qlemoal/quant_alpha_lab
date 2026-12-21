'''Dashboard loaders: read a run folder and build the runs table by hand-checkable numbers.'''
import json

import numpy as np
import pandas as pd

from src.dashboard import data


def _make_run(runs, name, net, metrics=True, cfg=None):
    run = runs / name
    (run / 'signals').mkdir(parents=True)
    (run / 'signals' / 'config.json').write_text(json.dumps(cfg or {}))
    if metrics:
        (run / 'backtest').mkdir()
        dates = pd.bdate_range('2020-01-01', periods=len(net))
        pd.DataFrame({'date': dates, 'net_ret': net}).to_parquet(run / 'backtest' / 'returns.parquet')
        m = {'sharpe': 1.5, 'sharpe_ci95': [0.5, 2.5], 'max_drawdown': -0.1, 'sharpe_vs_cost_multiplier': {'2x': 0.7},
             'alpha_regression': {'alpha_ann': 0.04, 'alpha_t': 2.1},
             'start': str(dates[1].date()), 'end': str(dates[-1].date())}
        (run / 'backtest' / 'metrics.json').write_text(json.dumps({'pre_holdout': m}))
    return run


def test_sortino_by_hand():
    net = pd.Series([0.01, -0.02, 0.03, -0.01])
    down = np.sqrt((0 + 0.02 ** 2 + 0 + 0.01 ** 2) / 4)
    assert np.isclose(data.sortino(net), net.mean() / down * np.sqrt(252))


def test_drawdown_counts_the_start_as_a_peak():
    dd = data.drawdown(pd.Series([-0.1, 0.05]))
    assert np.isclose(dd.iloc[0], -0.1) and np.isclose(dd.iloc[1], 0.9 * 1.05 - 1)


def test_runs_table_reads_metrics_and_cuts_returns_to_the_period(tmp_path):
    net = [0.5, 0.01, -0.02, 0.03, -0.01]          # the first day is outside the period: it must not enter the Sortino
    _make_run(tmp_path, '2026-01-02_idea', net)
    _make_run(tmp_path, '2026-01-01_x_cheat_placebo', [0.0] * 3, metrics=False, cfg={'cheat': True})
    t = data.runs_table(tmp_path, 'pre_holdout').set_index('run')
    row = t.loc['2026-01-02_idea']
    assert row['kind'] == 'research' and row['last stage'] == 'backtest'
    assert (row['Sharpe'], row['low'], row['high'], row['Sharpe 2× cost'], row['alpha t']) == (1.5, 0.5, 2.5, 0.7, 2.1)
    assert np.isclose(row['Sortino'], data.sortino(pd.Series(net[1:])))
    bench = t.loc['2026-01-01_x_cheat_placebo']
    assert bench['kind'] == 'benchmark' and np.isnan(bench['Sharpe'])

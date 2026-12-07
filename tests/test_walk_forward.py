'''Walk-forward: the first rebalance without a view must become a zero target, so that 09 sells the book.'''

import importlib
from datetime import date

import polars as pl

wf = importlib.import_module('scripts.pipeline.walk_forward')


def test_flat_dates_get_a_zero_target(tmp_path):
    f = tmp_path / 'weights.parquet'
    pl.DataFrame({'date': ['2020-01-03'] * 2, 'ticker': ['A', 'B'], 'weight': [0.5, -0.5]}).write_parquet(f)
    assert wf.close_flat_dates(f, ['2020-01-03', '2020-01-10'], ['2020-01-03', '2020-01-10', '2020-01-17']) == 1
    w = pl.read_parquet(f)
    assert w.filter(pl.col('date') == '2020-01-10')['weight'].to_list() == [0.0]
    pl.DataFrame({'date': [date(2020, 1, 3)], 'ticker': ['A'], 'weight': [0.5]}).write_parquet(f)
    assert wf.close_flat_dates(f, ['2020-01-10'], ['2020-01-10']) == 1

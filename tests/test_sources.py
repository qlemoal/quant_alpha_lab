'''Data from outside the dataset: the dates, the tickers and the ticks of a small example made by hand.'''
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.lab import sources
from src.lab.features import custom_features
from src.lab.panel import Panel


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'FILE', tmp_path / 'sources.json')
    monkeypatch.setattr(sources, 'CACHE', tmp_path / 'derived')
    monkeypatch.setattr(sources, 'BUILD', True)
    return tmp_path


def panel(n=6):
    days = [date(2024, 1, 1) + timedelta(d) for d in range(n)]
    return Panel(pl.DataFrame({'ticker': ['A'] * n + ['B'] * n, 'date': days * 2, 'x': np.arange(2.0 * n)}).lazy())


def test_a_table_is_known_only_after_its_delay_and_not_for_ever(lab):
    pl.DataFrame({'day': ['2024-01-01', '2024-01-03'], 'rate': [1.0, 2.0]}).write_csv(lab / 'rate.csv')
    sources.connect('rate', {'kind': 'table', 'files': str(lab / 'rate.csv'), 'date': 'day', 'lag_days': 1, 'max_age_days': 2})
    want = [None, 1, 1, 2, 2, 2]                                       # written on day 3, readable on day 4, valid 2 days
    assert panel().source('rate', 'rate').s.to_list() == want * 2      # one series: the same for every stock
    assert panel(8).source('rate', 'rate').s.to_list()[:8] == want + [None, None]
    with pytest.raises(KeyError, match='Columns: rate'):
        panel().source('rate', 'rates')


def test_a_table_with_stocks_joins_by_ticker(lab):
    d = [date(2024, 1, 2)] * 3
    pl.DataFrame({'date': d, 'ticker': ['A', 'B', 'TLT'], 'close': [5.0, 7.0, 90.0], 'fwdret': [9.0] * 3}).write_parquet(lab / 'px.parquet')
    sources.connect('px', {'kind': 'table', 'files': str(lab / 'px.parquet'), 'ticker': 'ticker'})
    assert panel(3).source('px', 'close').s.to_list() == [None, 5, 5, None, 7, 7]
    assert panel(3).source('px', 'close', only='TLT').s.to_list() == [None, 90, 90] * 2
    with pytest.raises(KeyError):
        panel(3).source('px', 'fwdret')                                # never a future return


def test_ticks_become_one_number_per_stock_and_day(lab):
    for t, k in (('A', 1), ('B', 10), ('OLD', 100)):
        (lab / 'ticks' / f'{t}.N').mkdir(parents=True)
        for day in (2, 3):
            # Excel days in GMT, as Reuters: 14:00 GMT = 09:00 in New York (before the open), 15:00 = 10:00, 16:00 = 11:00
            base = (datetime(2024, 1, day) - datetime(1899, 12, 30)).days
            pl.DataFrame({'xl': [base + 16 / 24, base + 14 / 24, base + 15 / 24], 'trade-volume': [3 * k * day, 999, k * day]}).write_parquet(
                lab / 'ticks' / f'{t}.N' / f'2024-01-0{day}-{t}.N-trade.parquet')
    e = {'kind': 'ticks', 'files': str(lab / 'ticks' / '{ticker}.{x}' / '{date}-{x}-trade.parquet'), 'time': 'xl', 'columns': {'trade-volume': 'volume'},
         'hours': ['09:30', '16:00'], 'tickers': {'OLD': 'OLD_2004'}}
    d = sources.connect('ticks', e)
    assert d['tickers'] == ['A', 'B', 'OLD_2004'] and d['size'] == '6 files'
    (lab / 'f').mkdir()
    (lab / 'f' / 'first.py').write_text("DESCRIPTION, SOURCE = 'volume of the first trade', 'ticks'\ndef daily(t):\n    return t['volume'][0]\n")
    (lab / 'f' / 'mean.py').write_text("DESCRIPTION, SOURCE, WINDOWS = 'x', 'ticks', [2]\ndef daily(t):\n    return t['volume'].sum()\n"
                                       "def feature(d, window):\n    return d['day'].ts_mean(window)\n")
    p = Panel(panel(4).lazy, custom_features(lab / 'f')[0])
    assert p['first'].s.to_list() == [None, 2, 3, None, None, 20, 30, None]      # sorted by time, and 09:00 is left out
    assert p['mean2'].s.to_list() == [None, None, 10, None, None, None, 100, None]
    assert 'day' not in p._cols                                                  # the number of one file never leaks into another


def test_a_page_never_starts_the_long_computation(lab, monkeypatch):
    test_ticks_become_one_number_per_stock_and_day(lab)
    for f in (lab / 'derived').glob('first_*'):
        f.unlink()
    monkeypatch.setattr(sources, 'BUILD', False)
    with pytest.raises(ValueError, match='press Test'):
        Panel(panel(4).lazy, custom_features(lab / 'f')[0])['first']


def test_a_wrong_entry_is_refused_and_not_saved(lab):
    for e, text in (({'kind': 'table', 'files': str(lab / 'no' / 'file.csv')}, 'does not exist'), ({'kind': 'other'}, 'kind must be')):
        with pytest.raises(ValueError, match=text):
            sources.connect('bad', e)
    with pytest.raises(ValueError, match='small letters'):
        sources.connect('../bad', {'kind': 'table'})
    assert sources.connected() == {}

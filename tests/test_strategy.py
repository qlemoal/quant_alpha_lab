'''Strategy files (src/signals/strategy.py): shape checks, the look-ahead test, the prior read by 05.'''
import numpy as np
import polars as pl
import pytest

from src.signals.priors import prior_for
from src.signals.strategy import load_strategy, add_strategy, check_no_lookahead

HEAD = "import polars as pl\nFAMILY = 'test'\nSIGN = 1\nINTUITION = 'x'\nREFERENCE = 'y'\n"


def _features():
    rng = np.random.default_rng(0)
    dates = pl.date_range(pl.date(2020, 1, 1), pl.date(2020, 3, 31), eager=True)
    return pl.DataFrame({'ticker': np.repeat(['A', 'B'], len(dates)), 'date': pl.concat([dates, dates]),
                         'logret': rng.normal(0, 0.01, 2 * len(dates)), 'fwdret': rng.normal(0, 0.01, 2 * len(dates))}).lazy()


def _write(tmp_path, name, body):
    f = tmp_path / f'{name}.py'
    f.write_text(HEAD + body)
    return f


def test_past_only_signal_passes_and_never_sees_fwdret(tmp_path):
    m = load_strategy(_write(tmp_path, 'past', "def signal(f):\n    return pl.col('logret').rolling_mean(5).over('ticker')\n"))
    check_no_lookahead(_features(), m)
    out = add_strategy(_features(), m).collect()
    assert 'past' in out.columns and 'fwdret' not in out.columns
    peek = load_strategy(_write(tmp_path, 'peek', "def signal(f):\n    return pl.col('fwdret')\n"))
    with pytest.raises(Exception):                   # the column does not exist for the strategy
        add_strategy(_features(), peek).collect()


@pytest.mark.parametrize('body', [
    "def signal(f):\n    return pl.col('logret').shift(-1).over('ticker')\n",          # tomorrow's return
    "def signal(f):\n    return pl.col('logret') - pl.col('logret').mean()\n",          # mean over ALL dates
])
def test_lookahead_is_refused(tmp_path, body):
    with pytest.raises(ValueError, match='uses the future'):
        check_no_lookahead(_features(), load_strategy(_write(tmp_path, 'cheat', body)))


def test_bad_shape_is_refused(tmp_path):
    with pytest.raises(ValueError, match='SIGN'):
        load_strategy(_write(tmp_path, 's', "SIGN = 2\ndef signal(f):\n    return pl.col('logret')\n"))
    with pytest.raises(ValueError, match='signal'):
        load_strategy(_write(tmp_path, 's', ''))


def test_prior_comes_from_the_strategy_file():
    p = prior_for('max_return_zscore_tanh')
    assert (p.family, p.sign) == ('lottery', -1)

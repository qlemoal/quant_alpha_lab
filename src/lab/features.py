'''
Custom features: one file in custom_features/ = one measurement (or one per window). They appear next to the
columns of features.parquet, in every strategy and every model, without running stage 03 again.

    custom_features/<name>.py
        GROUP       = 'volatility'                         where to list it
        DESCRIPTION = 'What it measures, in one line.'
        WINDOWS     = [20, 60]                             optional: one column per window, <name>20 and <name>60
        def feature(d, window):                            d is a Panel, same object as in a strategy
            return d['logret'].ts_skew(window)

A file may use the columns of other custom features. The same look-ahead checks as for a strategy apply.

FROM TICK DATA: two steps. daily() turns the ticks of ONE stock and ONE day into one number, feature() uses that number.

    SOURCE = 'trades'                                      a ticks source of the page Data
    def daily(t):                                          t = polars table [time, price, volume], sorted
        return t['volume'].sum()
    def feature(d, window):                                optional: without it the column is the number of the day
        return d['day'].ts_mean(window)                    d['day'] = what daily() returned
'''
from pathlib import Path

from config.paths import ROOT
from src.lab.panel import Column, to_series
from src.signals.strategy import load_module

FOLDER = ROOT / 'custom_features'

# The columns written by stage 03, for the Features page and the editor help. (prefix, group, what it is)
BUILT_IN = [
    ('open_adj', 'price', 'Open, adjusted for splits and dividends. The price at which the book trades.'),
    ('open', 'price', 'Open as quoted. Do not mix with the adjusted prices.'),
    ('high', 'price', 'High of the day, as quoted.'), ('low', 'price', 'Low of the day, as quoted.'),
    ('close_raw', 'price', 'Close, adjusted for splits only.'), ('close', 'price', 'Close, adjusted for splits and dividends.'),
    ('volume', 'liquidity', 'Shares traded in the day.'), ('dollar_volume', 'liquidity', 'Close x volume: dollars traded in the day.'),
    ('log_adv', 'liquidity', 'Log of the average dollar volume over the window. Low = hard to trade.'),
    ('logret', 'return', 'Log return of the day, close to close. Known at the close.'),
    ('mkt_logret', 'return', 'Average log return of all stocks that day: the market.'),
    ('mom', 'momentum', 'Past return over the window. mom252_21 skips the last month.'),
    ('vol', 'volatility', 'Std of the daily returns over the window.'),
    ('beta', 'risk', 'Sensitivity to the market over the window.'),
    ('n_tickers', 'other', 'Number of stocks with a price that day.'),
]


def describe(name: str) -> tuple:
    '''(group, description) of a built-in column.'''
    for prefix, group, text in sorted(BUILT_IN, key=lambda r: -len(r[0])):
        if name.startswith(prefix):
            return group, text
    return 'other', ''


def load_feature(path):
    '''Import a feature file and check its shape. Adds COLUMNS = {column name: window or None}.'''
    m = load_module(path)
    m.PATH, m.SOURCE = Path(path), getattr(m, 'SOURCE', None)
    if m.SOURCE and not callable(getattr(m, 'daily', None)):
        raise ValueError(f'{Path(path).name}: SOURCE needs a function daily(t) that returns one number for one stock and one day')
    if m.SOURCE and not hasattr(m, 'feature'):
        m.feature = lambda d, window=None: d['day']
    if not callable(getattr(m, 'feature', None)):
        raise ValueError(f'{Path(path).name}: define a function feature(d) that returns a column')
    m.GROUP, m.DESCRIPTION = getattr(m, 'GROUP', 'custom'), getattr(m, 'DESCRIPTION', '')
    if not m.DESCRIPTION:
        raise ValueError(f'{Path(path).name}: write DESCRIPTION, one line that says what it measures')
    m.WINDOWS = getattr(m, 'WINDOWS', None)
    m.COLUMNS = {f'{m.NAME}{w}': w for w in m.WINDOWS} if m.WINDOWS else {m.NAME: None}
    return m


def custom_features(folder: Path = FOLDER) -> "tuple[dict, dict, dict]":
    '''
    ({column: function(panel) -> Column}, {column: module}, {file: error}).
    A broken file is reported and left out: it must not stop the strategies that do not use it.
    '''
    makers, modules, errors = {}, {}, {}
    busy = set()

    def maker(col, m, w):
        def make(panel) -> Column:
            if col in busy:
                raise ValueError(f'custom feature {col} needs itself (a loop between feature files)')
            busy.add(col)
            before = panel._cols.pop('day', None)
            try:
                if m.SOURCE:
                    from src.lab import sources
                    panel._cols['day'] = Column(panel, sources.day_values(m, panel.keys))
                out = m.feature(panel) if w is None else m.feature(panel, w)
                return Column(panel, to_series(panel, out, f'{m.NAME}.feature'))
            finally:
                busy.discard(col)
                panel._cols.pop('day', None)
                if before is not None:
                    panel._cols['day'] = before
        return make

    for f in sorted(Path(folder).glob('*.py')):
        try:
            m = load_feature(f)
        except Exception as e:                      # user code: any error is possible, all are shown on the page
            errors[f.stem] = f'{type(e).__name__}: {e}'
            continue
        for col, w in m.COLUMNS.items():
            makers[col], modules[col] = maker(col, m, w), m
    return makers, modules, errors

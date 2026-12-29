'''
GOAL: make a strategy file read like the idea. This is the object `d` that signal(d) and feature(d) receive.

    def signal(d):
        reversal = -d['mom5'].cs_zscore()              compare the stocks of the same date
        calm     = d['logret'].ts_std(60).cs_rank()    60 past days of each stock, then rank the stocks
        return (reversal * calm).ts_mean(3)            any order, any nesting

THE TWO AXES
                    stock A  stock B  stock C
        day 1          .        .        .          cs_...  ACROSS stocks, one date   ->
        day 2          .        .        .          ts_...  ALONG time, one stock     v   (past only)
        day 3          .        .        .

    ts_ functions look at the past of ONE stock. They never mix two stocks and never look forward: there is no
    ts_ function that takes a negative lag. cs_ functions use the stocks of ONE date (only the investable ones when
    the dataset has a universe file).

WAYS OUT, when an operator is missing
    d['x'].wide()      a pandas table, dates x tickers. Do what you want with pandas, numpy, scipy.
    d.from_wide(df)    back to a column.
    d.source('us_prices', 'close', only='TLT')    data from outside this dataset (src/lab/sources.py, page Data)
    d.lazy             the raw polars LazyFrame (sorted by ticker, then date). signal(d) may also return a polars
                       expression, e.g. pl.col('logret').rolling_max(21).over('ticker').

Every operation is computed at once (no lazy graph), because polars refuses nested window expressions.
'''
import numpy as np
import pandas as pd
import polars as pl

KEYS = ['ticker', 'date']


class Panel:
    '''The features of one dataset, one column at a time. Never contains a future return.'''

    def __init__(self, lf: pl.LazyFrame, extra: "dict | None" = None, universe: "pl.LazyFrame | None" = None):
        names = lf.collect_schema().names()
        lf = lf.select([c for c in names if not c.startswith('fwdret')]).sort(KEYS)
        self.lazy = lf
        self._extra = extra or {}                   # {name: function(panel) -> Column}: the custom features
        self._cols, self._names = {}, [c for c in lf.collect_schema().names() if c not in KEYS]
        self.keys = lf.select(KEYS).collect()
        self._mask = None
        if universe is not None:
            self._mask = (self.keys.join(universe.select('date', 'ticker', 'in_universe').collect(), on=['date', 'ticker'],
                                         how='left', maintain_order='left')['in_universe'].fill_null(False))

    @property
    def columns(self) -> list:
        return self._names + sorted(self._extra)

    def __getitem__(self, name: str) -> 'Column':
        if name in self._cols:
            return self._cols[name]
        if name in self._names:
            s = self.lazy.select(pl.col(name)).collect()[name]
            col = Column(self, s.cast(pl.Float64) if s.dtype.is_numeric() or s.dtype == pl.Boolean else s)
        elif name in self._extra:
            col = self._extra[name](self)
        elif name.startswith('fwdret'):
            raise KeyError(f"'{name}' is a FUTURE return. A signal may not use it.")
        else:
            from difflib import get_close_matches
            near = get_close_matches(name, self.columns, n=3)
            raise KeyError(f"no column '{name}'." + (f' Did you mean {", ".join(near)}?' if near else '')
                           + ' See the Features page for the full list.')
        self._cols[name] = col
        return col

    def column(self, values) -> 'Column':
        '''Column from an array or a polars Series with one value per row (order: ticker, then date).'''
        s = values if isinstance(values, pl.Series) else pl.Series(np.asarray(values, dtype=float))
        if len(s) != self.keys.height:
            raise ValueError(f'{len(s)} values for {self.keys.height} rows: keep one value per (ticker, date)')
        return Column(self, s)

    def from_wide(self, df: pd.DataFrame) -> 'Column':
        '''A pandas table (index = dates, columns = tickers) back to a column.'''
        long = (pl.from_pandas(df.rename_axis('date').reset_index()).unpivot(index='date', variable_name='ticker', value_name='v')
                .with_columns(pl.col('date').cast(self.keys.schema['date']), pl.col('v').cast(pl.Float64)))
        return Column(self, self.keys.join(long, on=['date', 'ticker'], how='left', maintain_order='left')['v'])

    def source(self, name: str, column: str, only: "str | None" = None) -> 'Column':
        '''A column of a connected table or of another dataset: the last value known at the close of each day.
        only='TLT': take one series of the table and give it to every stock.'''
        from src.lab import sources
        return Column(self, sources.as_of(self.keys, name, column, only))

    def where(self, condition, yes, no) -> 'Column':
        '''yes where the condition is true, no elsewhere (columns or numbers).'''
        return condition.then(yes, no)


def _val(x):
    return x.s if isinstance(x, Column) else x


class Column:
    '''One number per (ticker, date).'''

    def __init__(self, panel: Panel, s: pl.Series):
        self.p, self.s = panel, s.alias('x')

    # ---- arithmetic
    def _new(self, s) -> 'Column':
        return Column(self.p, s)

    def _bin(self, other, f) -> 'Column':
        return self._new(f(self.s, _val(other)))

    def __add__(self, o): return self._bin(o, lambda a, b: a + b)
    def __radd__(self, o): return self._bin(o, lambda a, b: a + b)
    def __sub__(self, o): return self._bin(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._bin(o, lambda a, b: -a + b)
    def __mul__(self, o): return self._bin(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._bin(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._bin(o, lambda a, b: a / b)._finite()
    def __rtruediv__(self, o): return self._new((self.s * 0 + o) / self.s)._finite()
    def __pow__(self, k): return self._new(self.s ** k)._finite()
    def __neg__(self): return self._new(-self.s)
    def __abs__(self): return self._new(self.s.abs())
    def __gt__(self, o): return self._bin(o, lambda a, b: a > b)
    def __ge__(self, o): return self._bin(o, lambda a, b: a >= b)
    def __lt__(self, o): return self._bin(o, lambda a, b: a < b)
    def __le__(self, o): return self._bin(o, lambda a, b: a <= b)
    def __and__(self, o): return self._bin(o, lambda a, b: a & b)
    def __or__(self, o): return self._bin(o, lambda a, b: a | b)
    def __invert__(self): return self._new(~self.s)
    def __len__(self): return len(self.s)

    def __bool__(self):
        raise TypeError('a column holds one value per stock and date: use & | ~ and .then(a, b), not and / or / if')

    def _expr(self, e: pl.Expr, by: "str | None" = None, **more) -> 'Column':
        '''Evaluate a polars expression on x (and more columns), inside each ticker or each date.'''
        df = self.p.keys.with_columns(x=self.s, **{k: v.s for k, v in more.items()})
        return self._new(df.select((e.over(by) if by else e).alias('x'))['x'])

    def _finite(self) -> 'Column':
        return self._expr(pl.when(pl.col('x').is_finite()).then(pl.col('x')))

    def log(self): return self._new(self.s.log())._finite()
    def exp(self): return self._new(self.s.exp())._finite()
    def sqrt(self): return self._new(self.s.sqrt())._finite()
    def sign(self): return self._new(self.s.sign())
    def tanh(self): return self._new(self.s.tanh())
    def clip(self, low, high): return self._new(self.s.clip(low, high))
    def fill(self, value): return self._new(self.s.fill_nan(None).fill_null(value))

    def then(self, yes, no) -> 'Column':
        '''(d['mom5'] > 0).then(a, b): a where true, b elsewhere.'''
        def e(v):
            return pl.lit(v.s) if isinstance(v, Column) else pl.lit(v)
        df = pl.DataFrame({'c': self.s})
        return self._new(df.select(pl.when(pl.col('c')).then(e(yes)).otherwise(e(no)).cast(pl.Float64).alias('x'))['x'])

    # ---- along time, one stock, past only
    def _w(self, w: int, least: int = 1) -> int:
        if int(w) != w or w < least:
            raise ValueError(f'the window or lag must be a whole number >= {least}, got {w} (a negative lag is the future)')
        return int(w)

    def ts_lag(self, k=1): return self._expr(pl.col('x').shift(self._w(k, 0)), 'ticker')
    def ts_delta(self, k=1): return self._expr(pl.col('x') - pl.col('x').shift(self._w(k)), 'ticker')
    def ts_return(self, k=1): return self._expr(pl.col('x') / pl.col('x').shift(self._w(k)) - 1, 'ticker')._finite()
    def ts_mean(self, w): return self._expr(pl.col('x').rolling_mean(self._w(w)), 'ticker')
    def ts_sum(self, w): return self._expr(pl.col('x').rolling_sum(self._w(w)), 'ticker')
    def ts_std(self, w): return self._expr(pl.col('x').rolling_std(self._w(w, 2)), 'ticker')
    def ts_max(self, w): return self._expr(pl.col('x').rolling_max(self._w(w)), 'ticker')
    def ts_min(self, w): return self._expr(pl.col('x').rolling_min(self._w(w)), 'ticker')
    def ts_median(self, w): return self._expr(pl.col('x').rolling_median(self._w(w)), 'ticker')
    def ts_skew(self, w): return self._expr(pl.col('x').rolling_skew(self._w(w, 3)), 'ticker')._finite()
    def ts_ema(self, half_life): return self._expr(pl.col('x').ewm_mean(half_life=half_life, ignore_nulls=True), 'ticker')

    def ts_zscore(self, w):
        '''How unusual is today for THIS stock: (x - mean of w days) / std of w days.'''
        return ((self - self.ts_mean(w)) / self.ts_std(w))

    def ts_rank(self, w):
        '''Place of today inside the last w days of the stock, from 0 (lowest) to 1 (highest).'''
        lo, hi = self.ts_min(w), self.ts_max(w)
        return (self - lo) / (hi - lo)

    def ts_corr(self, other: 'Column', w):
        '''Correlation of two columns over the last w days, stock by stock.'''
        w = self._w(w, 3)
        df = self.p.keys.with_columns(x=self.s, y=other.s)
        mean = {k: pl.col(k).rolling_mean(w).over('ticker') for k in ('x', 'y')}
        df = df.with_columns(xy=pl.col('x') * pl.col('y'), xx=pl.col('x') ** 2, yy=pl.col('y') ** 2, mx=mean['x'], my=mean['y'])
        df = df.with_columns([pl.col(k).rolling_mean(w).over('ticker').alias('m' + k) for k in ('xy', 'xx', 'yy')])
        cov = pl.col('mxy') - pl.col('mx') * pl.col('my')
        var = (pl.col('mxx') - pl.col('mx') ** 2) * (pl.col('myy') - pl.col('my') ** 2)
        return self._new(df.select(pl.when(var > 1e-24).then(cov / var.sqrt()).clip(-1, 1).alias('x'))['x'])._finite()

    # ---- across the stocks of one date
    def _cs(self, e: pl.Expr) -> 'Column':
        x = self if self.p._mask is None else self._new(
            pl.DataFrame({'x': self.s, 'm': self.p._mask}).select(pl.when('m').then('x'))['x'])
        return x._expr(e, 'date')

    def cs_mean(self): return self._cs(pl.col('x').mean())
    def cs_demean(self): return self - self.cs_mean()

    def cs_zscore(self):
        '''(x - mean of the date) / std of the date. 0 = an average stock.'''
        return ((self - self.cs_mean()) / self._cs(pl.col('x').std()))

    def cs_rank(self):
        '''Rank among the stocks of the date, from -1 (lowest) to +1 (highest). Immune to outliers.'''
        n = pl.col('x').count()
        return self._cs(pl.when(n > 1).then(2 * (pl.col('x').rank() - 1) / (n - 1) - 1))

    def cs_neutralise(self, *others: 'Column'):
        '''What is left of x after a regression, date by date, on the other columns (z-scored). Removes their bet.'''
        y, X = self.cs_zscore().s.to_numpy(), [o.cs_zscore().s.fill_null(0.0).to_numpy() for o in others]
        order = np.argsort(self.p.keys['date'].to_numpy(), kind='stable')
        d = self.p.keys['date'].to_numpy()[order]
        cuts = np.r_[0, np.flatnonzero(d[1:] != d[:-1]) + 1, len(d)]
        out = np.full(len(y), np.nan)
        for a, b in zip(cuts[:-1], cuts[1:]):
            i = order[a:b]
            i = i[np.isfinite(y[i])]
            if len(i) > len(X) + 2:
                A = np.column_stack([np.ones(len(i))] + [x[i] for x in X])
                out[i] = y[i] - A @ np.linalg.lstsq(A, y[i], rcond=None)[0]
        return self._new(pl.Series(out).fill_nan(None))

    # ---- ways out
    def wide(self) -> pd.DataFrame:
        '''A pandas table: index = dates, columns = tickers.'''
        t = self.p.keys.with_columns(x=self.s).pivot(on='ticker', index='date', values='x').sort('date')
        return t.to_pandas().set_index('date')

    def to_numpy(self) -> np.ndarray:
        return self.s.cast(pl.Float64).to_numpy()

    def __repr__(self):
        s = self.s.cast(pl.Float64)
        return (f'<Column {len(s):,} rows, {s.null_count() / max(len(s), 1):.0%} missing, mean {s.mean() or 0:.4g}, '
                f'min {s.min() if s.min() is not None else float("nan"):.4g}, max {s.max() if s.max() is not None else float("nan"):.4g}>')


def to_series(panel: Panel, out, name: str) -> pl.Series:
    '''The return value of signal() or feature() -> one float per row, NaN and inf -> null.'''
    if isinstance(out, pl.Expr):
        out = Column(panel, panel.lazy.select(out.alias('x')).collect()['x'])
    elif isinstance(out, pd.DataFrame):
        out = panel.from_wide(out)
    elif isinstance(out, (np.ndarray, pl.Series)):
        out = panel.column(out)
    if not isinstance(out, Column):
        raise ValueError(f'{name} must return a column (d[...] ...) or a polars expression, not {type(out).__name__}. '
                         'Is there a return statement?')
    if len(out) != panel.keys.height:
        raise ValueError(f'{name} returned {len(out)} values for {panel.keys.height} rows: one value per (ticker, date) is needed')
    return Column(panel, out.s.cast(pl.Float64))._finite().s

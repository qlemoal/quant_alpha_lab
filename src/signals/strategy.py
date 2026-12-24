'''
A strategy file: one idea = one Python file in strategies/. The file name is the name of the strategy.

TWO KINDS, ONE SHAPE

    RULE  (KIND = 'signal', the default)              MODEL  (KIND = 'model', machine learning)
    ------------------------------------              ------------------------------------------
    FAMILY, SIGN, INTUITION, REFERENCE                FAMILY, INTUITION, REFERENCE   (SIGN is always +1)
    TRANSFORM = 'zscore_tanh'    optional             FEATURES = ['mom5', 'vol60', ...]
    GRID = {'window': [10, 20, 40]}  optional         HORIZON = 20                    optional, days to predict
    def signal(d, window=20):                         def model():
        return d['logret'].ts_max(window)                 return [estimator, ...]    scikit-learn, simplest first

    d is a Panel (src/lab/panel.py): d['mom5'].cs_rank(), d['logret'].ts_std(60) ...
    A polars expression is accepted too: return pl.col('logret').rolling_max(21).over('ticker')

    FAMILY, SIGN, INTUITION and REFERENCE are the PRIOR. Write them BEFORE the test, do not change them after it.
    GRID lists parameter values to try, only to see if the result is a plateau or a spike. Every value is a trial.

WHERE IT RUNS
    the app          streamlit run app/dashboard.py          (Design -> Test -> Evaluate -> Add to a book)
    the lab CLI      python -m src.lab.cli evaluate max_return --dataset SYNTH_NL
    the pipeline     04_generate_signals.py --spec strategies/max_return.py [--with_base]      (rules only)
'''
import hashlib
import importlib.util
from pathlib import Path

import polars as pl

TRANSFORMS = ('zscore_tanh', 'zscore_clip', 'zscore', 'rank', 'decile')
PRIOR_FIELDS = {'FAMILY': str, 'INTUITION': str, 'REFERENCE': str}
MAX_GRID = 30


def load_module(path):
    '''Import one Python file by path. Always the file as it is now, never a cached copy.'''
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'strategy file not found: {path}')
    spec = importlib.util.spec_from_file_location(f'user_{path.stem}', path)
    m = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), 'exec'), m.__dict__)
    m.NAME, m.CODE_HASH = path.stem, hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return m


def load_strategy(path):
    '''Import a strategy file and check its shape. Adds NAME, CODE_HASH and the defaults. Raises ValueError.'''
    m = load_module(path)
    name = Path(path).name
    for field, kind in PRIOR_FIELDS.items():
        v = getattr(m, field, None)
        if not isinstance(v, kind) or not str(v).strip():
            raise ValueError(f'{name}: {field} must be a non-empty {kind.__name__}. Write it before you test the idea.')
    m.KIND = getattr(m, 'KIND', 'signal')
    if m.KIND not in ('signal', 'model'):
        raise ValueError(f"{name}: KIND must be 'signal' or 'model', not {m.KIND!r}")
    m.HORIZON = getattr(m, 'HORIZON', None)
    m.GRID = getattr(m, 'GRID', None) or {}
    m.TRANSFORM = getattr(m, 'TRANSFORM', 'zscore_tanh')
    m.PARAMS = getattr(m, 'PARAMS', {})
    if m.TRANSFORM not in TRANSFORMS:
        raise ValueError(f'{name}: TRANSFORM must be one of {TRANSFORMS}')

    if m.KIND == 'model':
        m.SIGN = 1                                   # a prediction of the return: higher is always better
        if not callable(getattr(m, 'model', None)):
            raise ValueError(f'{name}: define a function model() that returns one estimator or a list, simplest first')
        if not isinstance(getattr(m, 'FEATURES', None), (list, tuple)) or not m.FEATURES:
            raise ValueError(f'{name}: FEATURES must be a list of column names')
        return m
    if getattr(m, 'SIGN', None) not in (1, -1):
        raise ValueError(f'{name}: SIGN must be +1 (high value = buy) or -1 (high value = sell)')
    if not callable(getattr(m, 'signal', None)):
        raise ValueError(f'{name}: define a function signal(d) that returns a column')
    n = 1
    for values in m.GRID.values():
        n *= len(values)
    if n > MAX_GRID:
        raise ValueError(f'{name}: GRID has {n} combinations, the limit is {MAX_GRID}. Each one is a trial.')
    return m


def raw_signal(panel, m, params: "dict | None" = None) -> pl.Series:
    '''The raw value of a rule, one per row of panel.keys (sorted by ticker, date).'''
    from src.lab.panel import to_series
    return to_series(panel, m.signal(panel, **(params or {})), f'{m.NAME}.signal')


def add_strategy(lf: pl.LazyFrame, m, extra: "dict | None" = None, universe: "pl.LazyFrame | None" = None) -> pl.LazyFrame:
    '''Add the column m.NAME to the features (used by stage 04). The function never sees a future column.'''
    from src.lab.panel import Panel
    if m.KIND == 'model':
        raise ValueError(f'{m.NAME} is a model: run it in the app or with python -m src.lab.cli, not in stage 04')
    if m.NAME in lf.collect_schema().names():
        raise ValueError(f'strategy name {m.NAME} is already a column of the features: rename the file')
    panel = Panel(lf, extra, universe)
    return panel.lazy.with_columns(raw_signal(panel, m).alias(m.NAME))


def check_no_lookahead(lf: pl.LazyFrame, m, tol: float = 1e-9, extra: "dict | None" = None,
                       universe: "pl.LazyFrame | None" = None, at: float = 0.5) -> str:
    '''
    The truncation test. Compute the signal on all dates and on the dates up to a cut (default: the middle date).
    On the dates before the cut, both must be equal: a value that changes when the future is removed used the future.
    Returns the cut date. Raises ValueError with an example row if the test fails.
    '''
    dates = lf.select(pl.col('date').unique().sort()).collect()['date']
    cut = dates[int(len(dates) * at)]
    key = ['ticker', 'date']
    full = add_strategy(lf, m, extra, universe).filter(pl.col('date') <= cut).select(key + [m.NAME])
    part = add_strategy(lf.filter(pl.col('date') <= cut), m, extra, universe).select(key + [pl.col(m.NAME).alias('cut')])
    both = full.join(part, on=key, how='full', coalesce=True).collect()
    a, b = both[m.NAME], both['cut']
    bad = both.filter((a.is_null() != b.is_null()) | ((a - b).abs() > tol * (1 + a.abs())).fill_null(False))
    if bad.height:
        r = bad.row(0, named=True)
        raise ValueError(f'{m.NAME} uses the future: on {r["date"]} for {r["ticker"]} the value is {r[m.NAME]} with all '
                         f'the data and {r["cut"]} with the data up to {cut} only ({bad.height} rows differ)')
    return str(cut)

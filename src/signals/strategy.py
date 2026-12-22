'''
A strategy file: one idea = one Python file in strategies/.

THE SHAPE OF THE FILE  (copy strategies/max_return.py)

    strategies/<name>.py                 the file name IS the signal name (e.g. max_return)
        FAMILY    = 'lottery'            signals of one family are the same bet (06 averages them)
        SIGN      = -1                   +1: a HIGH value predicts a HIGH return. -1: the opposite.
        INTUITION = '...'                who loses money to you, and why it lasts. One or two sentences.
        REFERENCE = '...'                the paper, or 'own idea'
        TRANSFORM = 'zscore_tanh'        optional: how 04 compares the stocks of one date (default zscore_tanh)
        PARAMS    = {}                   optional: parameters of the transform

        def signal(f):                   f = the features (LazyFrame, sorted by ticker then date)
            return <polars expression>   the RAW value of the idea for each (ticker, date)

    FAMILY, SIGN, INTUITION and REFERENCE are the prior. Write them BEFORE you run 05, and do not change them
    after you saw the result. Stage 05 reads them from this file (src/signals/priors.py).

HOW STAGE 04 USES IT

    features.parquet ──> drop the future columns (fwdret...) ──> signal(f) ──> new column <name>
                                                                                  │
          check: the value of a date does not change when later dates are removed ┘  (no look-ahead)
                                                                                  │
                         then the same path as every other signal:  universe ──> TRANSFORM ──> 05 ...

    python scripts/pipeline/04_generate_signals.py --date 2026-12-21 --tag maxret --spec strategies/max_return.py
        the idea ALONE.
    ... --tag maxret_book --spec strategies/max_return.py --with_base
        the idea + every signal of SIGNAL_SPECS (the base book).

    Every version of the file counts as a new trial in 05 (its code hash is part of the spec).
'''
import hashlib
import importlib.util
from pathlib import Path

import polars as pl

TRANSFORMS = ('zscore_tanh', 'zscore_clip', 'zscore', 'rank', 'decile')
PRIOR_FIELDS = {'FAMILY': str, 'SIGN': int, 'INTUITION': str, 'REFERENCE': str}


def load_strategy(path):
    '''Import a strategy file and check its shape. Adds NAME (the file name) and CODE_HASH. Raises ValueError.'''
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'strategy file not found: {path}')
    spec = importlib.util.spec_from_file_location(f'strategy_{path.stem}', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    for field, kind in PRIOR_FIELDS.items():
        if not isinstance(getattr(m, field, None), kind) or getattr(m, field) in ('', None):
            raise ValueError(f'{path.name}: {field} must be a non-empty {kind.__name__}')
    if m.SIGN not in (1, -1):
        raise ValueError(f'{path.name}: SIGN must be +1 or -1, not {m.SIGN}')
    if not callable(getattr(m, 'signal', None)):
        raise ValueError(f'{path.name}: define a function signal(f) that returns a polars expression')
    m.TRANSFORM = getattr(m, 'TRANSFORM', 'zscore_tanh')
    m.PARAMS = getattr(m, 'PARAMS', {})
    if m.TRANSFORM not in TRANSFORMS:
        raise ValueError(f'{path.name}: TRANSFORM must be one of {TRANSFORMS}')
    m.NAME = path.stem
    m.CODE_HASH = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return m


def add_strategy(lf: pl.LazyFrame, m) -> pl.LazyFrame:
    '''Add the column m.NAME = m.signal(features). The function never sees a future column.'''
    if m.NAME in lf.collect_schema().names():
        raise ValueError(f'strategy name {m.NAME} is already a column of the features: rename the file')
    lf = lf.sort('ticker', 'date')
    past = lf.select([c for c in lf.collect_schema().names() if not c.startswith('fwdret')])
    expr = m.signal(past)
    if not isinstance(expr, pl.Expr):
        raise ValueError(f'{m.NAME}.signal must return a polars expression, not {type(expr).__name__}')
    return past.with_columns(expr.cast(pl.Float64).alias(m.NAME))


def check_no_lookahead(lf: pl.LazyFrame, m, tol: float = 1e-9) -> str:
    '''
    The truncation test. Compute the signal on all dates and on the dates up to a cut (the middle date).
    On the dates before the cut, both must be equal: a value that changes when the future is removed used the future.
    Returns the cut date. Raises ValueError with an example row if the test fails.
    '''
    dates = lf.select(pl.col('date').unique().sort()).collect()['date']
    cut = dates[len(dates) // 2]
    key = ['ticker', 'date']
    full = add_strategy(lf, m).filter(pl.col('date') <= cut).select(key + [m.NAME])
    part = add_strategy(lf.filter(pl.col('date') <= cut), m).select(key + [pl.col(m.NAME).alias('cut')])
    both = full.join(part, on=key, how='full', coalesce=True).collect()
    a, b = both[m.NAME], both['cut']
    bad = both.filter((a.is_null() != b.is_null()) | ((a - b).abs() > tol * (1 + a.abs())).fill_null(False))
    if bad.height:
        r = bad.row(0, named=True)
        raise ValueError(f'{m.NAME} uses the future: on {r["date"]} for {r["ticker"]} the value is {r[m.NAME]} with all '
                         f'the data and {r["cut"]} with the data up to {cut} only ({bad.height} rows differ)')
    return str(cut)

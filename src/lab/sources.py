'''
Data that does not come from the stages 01 to 03: another project, a file you bought, tick data. You connect it once
(page Data, or config/sources.json). It is never copied and never changed. Then a feature can use it.

    KIND       WHAT IT IS                                    HOW A FEATURE READS IT
    dataset    a market of this lab (SP500, SYNTH ...)       d.source('SP500', 'mom5')
    table      one row per day, or per stock and day         d.source('us_prices', 'close')
                                                             d.source('us_prices', 'close', only='TLT')   one series, for all stocks
    ticks      one file per day, many rows inside the day    SOURCE = 'trades'  +  def daily(t)           (features.py)

SAME TICKER, OTHER COMPANY. Symbols are used again: DD was DuPont in 2006 and is another company today. The entry can
rename them:  "tickers": {"DD": "DD_old"}. Compare the daily returns of the two sources before you trust a mix.

THE CLOCK. A row dated t is used from the close of day t, never before.
    table      the last value with  date + lag_days <= t.  lag_days = days between the date in the file and the day when
               you could read it (a balance sheet of 31 March is published in May: lag_days = 60).
               After max_age_days without news the value is missing, so an old number does not live for ever.
    ticks      the ticks of day t make ONE number of day t. We trade at the open of t+1. So no tick of the future can enter.

WHERE RESULTS GO
    data/derived/       one parquet per tick feature: [ticker, date, x]. Safe to delete, it is built again.
'''
import ast
import hashlib
import json
import re
import time as clock
from pathlib import Path

import numpy as np
import polars as pl

from config.paths import ROOT

FILE = ROOT / 'config' / 'sources.json'
CACHE = ROOT / 'data' / 'derived'
BUILD = False                       # True in the jobs (cli.py). A page never starts a computation of some minutes by accident
KINDS = ('table', 'ticks')
ZONE = 'America/New_York'


# ----------------------------------------------------------------------------- the list
def connected() -> dict:
    '''{name: entry} of config/sources.json.'''
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def registry() -> dict:
    '''The connected sources + the datasets of the lab.'''
    from src.lab.dataset import datasets
    own = {n: {'kind': 'dataset', 'files': str(p / 'features' / 'features.parquet'), 'date': 'date', 'ticker': 'ticker',
               'about': 'Dataset of the lab: daily prices and features (stages 01 to 03)'} for n, p in datasets().items()}
    return {**connected(), **own}


def entry(name: str) -> dict:
    r = registry()
    if name not in r:
        raise KeyError(f"no source '{name}'. Connected: {', '.join(r)}. Add one on the page Data.")
    return r[name]


def connect(name: str, e: dict) -> dict:
    '''Check an entry, save it, return its description (info). Raises ValueError with a sentence for people.'''
    if not re.fullmatch(r'[a-z][a-z0-9_]{1,39}', name or ''):
        raise ValueError('the name uses small letters, digits and _ only, and starts with a letter')
    if name in registry() and name not in connected():
        raise ValueError(f'{name} is the name of a dataset')
    if e.get('kind') not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}')
    d = describe(e)                                    # reads the files: a wrong path or column stops here
    FILE.write_text(json.dumps({**connected(), name: e}, indent=2) + '\n')
    return d


# ----------------------------------------------------------------------------- files
def _path(e: dict) -> str:
    return str(Path(e['files']).expanduser())


def index(e: dict, fresh: bool = False) -> pl.DataFrame:
    '''[path, date, ticker] of a ticks source. files is a pattern: {date} = 2006-05-24, {ticker}, {x} = anything.'''
    f = CACHE / f'index_{_hash(e["files"], e.get("tickers"))}.parquet'
    if f.exists() and not fresh:
        return pl.read_parquet(f)
    pat = _path(e)
    if '{date}' not in pat:
        raise ValueError('the file pattern of a ticks source needs {date}, e.g. /data/trades/{ticker}/{date}.parquet')
    root = Path(pat.split('{')[0]).parent if not pat.split('{')[0].endswith('/') else Path(pat.split('{')[0])
    rx, seen = '', set()
    for part in re.split(r'(\{\w+\})', pat[len(str(root)) + 1:]):
        if part in ('{date}', '{ticker}') and part not in seen:
            rx += r'(?P<date>\d{4}-?\d\d-?\d\d)' if part == '{date}' else r'(?P<ticker>[^/]+?)'
            seen.add(part)
        else:
            rx += r'[^/]*' if part.startswith('{') and part.endswith('}') else re.escape(part)
    rows = []
    for p in root.glob(re.sub(r'\{\w+\}', '*', pat[len(str(root)) + 1:])):
        m = re.fullmatch(rx, str(p.relative_to(root)))
        if m:
            g = m.groupdict()
            rows.append((str(p), g['date'].replace('-', ''), _rename(e, g.get('ticker'))))
    if not rows:
        raise ValueError(f'no file matches {pat}')
    df = pl.DataFrame(rows, schema={'path': pl.Utf8, 'date': pl.Utf8, 'ticker': pl.Utf8}, orient='row').with_columns(pl.col('date').str.to_date('%Y%m%d')).sort('date', 'ticker')
    f.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(f)
    return df


def _rename(e: dict, t):
    return e.get('tickers', {}).get(t, t) if t else None


def _hash(*x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


def read_day(e: dict, path: str) -> pl.DataFrame:
    '''
    One file, tidy: [time, ...] sorted, or [ticker, time, value] when the file has one column per stock.
    time is the New York clock. Rows outside e['hours'] are dropped.
    '''
    df = pl.read_parquet(path) if path.endswith('.parquet') else pl.read_csv(path, infer_schema_length=5000)
    t = e.get('time', 'time')
    if t not in df.columns:
        raise ValueError(f'no time column "{t}" in {Path(path).name}. Columns: {", ".join(df.columns[:8])}')
    if df[t].dtype.is_numeric():                       # Excel days since 1899-12-30, GMT: the format of Reuters TRTH
        us = ((df[t] - 25569.0) * 86_400_000_000).round(0).cast(pl.Int64)
        when = us.cast(pl.Datetime('us')).dt.replace_time_zone('UTC').dt.convert_time_zone(ZONE)
    else:
        when = df[t].str.to_datetime() if df[t].dtype == pl.Utf8 else df[t]
        when = when.dt.convert_time_zone(ZONE) if when.dtype.time_zone else when.dt.replace_time_zone(ZONE, non_existent='null', ambiguous='null')
    df = df.drop(t).with_columns(when.alias('time').cast(pl.Datetime('us', ZONE)))
    if e.get('value'):                                 # one column per stock
        df = df.unpivot(index='time', variable_name='ticker', value_name=e['value'])
        cut = e.get('ticker_ends_at')
        if cut:
            df = df.with_columns(pl.col('ticker').str.split(cut).list.first())
        if e.get('tickers'):
            df = df.with_columns(pl.col('ticker').replace(e['tickers']))
    elif e.get('columns'):
        df = df.select(['time'] + [pl.col(a).cast(pl.Float64).alias(b) for a, b in e['columns'].items() if a in df.columns])
    if e.get('hours'):
        a, b = e['hours']
        df = df.filter(pl.col('time').dt.strftime('%H:%M').is_between(pl.lit(a), pl.lit(b), closed='left'))
    return df.sort('time')


def scan(e: dict) -> pl.LazyFrame:
    '''A table or a dataset, date as a date.'''
    p = _path(e)
    lf = pl.scan_parquet(p) if p.endswith('.parquet') else pl.scan_csv(p, infer_schema_length=5000)
    names, date = lf.collect_schema().names(), e.get('date', 'date')
    for need in [date] + ([e['ticker']] if e.get('ticker') else []):
        if need not in names:
            raise ValueError(f'no column "{need}" in {Path(p).name}. Columns: {", ".join(names[:12])}')
    dt = lf.collect_schema()[date]
    d = pl.col(date).str.to_date() if dt == pl.Utf8 else pl.col(date).cast(pl.Date)
    lf = lf.with_columns(d.alias(date)).rename({a: b for a, b in ((date, 'date'), (e.get('ticker') or 'ticker', 'ticker')) if a != b and a in names})
    return lf.select([c for c in lf.collect_schema().names() if not c.lower().startswith('fwd')])       # never a future return


def describe(e: dict) -> dict:
    '''{first, last, stocks, size, columns {name: type}, tickers}: for the page Data.'''
    if not Path(re.split(r'\{', _path(e))[0]).parent.exists():
        raise ValueError(f'this folder does not exist: {Path(re.split(r"{", _path(e))[0]).parent}')
    if e['kind'] == 'ticks':
        ix = index(e)
        day = read_day(e, ix['path'][ix.height // 2])
        names = sorted(ix['ticker'].drop_nulls().unique().to_list()) or sorted(day['ticker'].unique().to_list())
        return {'first': ix['date'].min(), 'last': ix['date'].max(), 'tickers': names, 'size': f'{ix.height:,} files',
                'columns': {c: str(t).split('(')[0] for c, t in day.schema.items()}}
    lf = scan(e)
    a = lf.select(pl.col('date').min().alias('a'), pl.col('date').max().alias('b'), pl.len().alias('n')).collect().row(0)
    names = lf.select(pl.col('ticker').unique().sort()).collect()['ticker'].drop_nulls().to_list() if e.get('ticker') else []
    return {'first': a[0], 'last': a[1], 'tickers': names, 'size': f'{a[2]:,} rows',
            'columns': {c: str(t).split('(')[0] for c, t in lf.collect_schema().items() if c not in ('date', 'ticker')}}


# ----------------------------------------------------------------------------- tables: d.source(...)
def as_of(keys: pl.DataFrame, name: str, column: str, only: "str | None" = None) -> pl.Series:
    '''The last value known at the close of each row of keys [ticker, date].'''
    e = entry(name)
    if e['kind'] == 'ticks':
        raise ValueError(f"'{name}' is tick data: write SOURCE = '{name}' and def daily(t) in a feature file (template \"Tick data\")")
    lf, by = scan(e), bool(e.get('ticker'))
    names = [c for c in lf.collect_schema().names() if c not in ('date', 'ticker')]
    if column not in names:
        raise KeyError(f"no column '{column}' in {name}. Columns: {', '.join(names)}")
    if only is not None:
        if not by:
            raise ValueError(f'{name} has no stock column, so only=... has no meaning')
        lf, by = lf.filter(pl.col('ticker') == only), False
    if by:
        lf = lf.filter(pl.col('ticker').is_in(keys['ticker'].unique().to_list()))
    on = ['ticker'] if by else []
    right = (lf.select(on + ['date', pl.col(column).cast(pl.Float64).alias('v')]).filter(pl.col('v').is_not_null())
             .with_columns(pl.col('date').dt.offset_by(f'{int(e.get("lag_days", 0))}d').cast(keys.schema['date'])).collect()
             .unique(on + ['date'], keep='last', maintain_order=True).sort('date'))
    if right.height == 0:
        raise ValueError(f'{name} has no value ' + (f"for only='{only}'" if only else 'for the stocks of this dataset (no common ticker)'))
    left = keys.select('ticker', 'date').with_row_index('i').sort('date')
    out = left.join_asof(right, on='date', by='ticker' if by else None, strategy='backward', tolerance=f'{int(e.get("max_age_days", 10))}d')
    return out.sort('i')['v']


# ----------------------------------------------------------------------------- ticks: one number per stock and day
def daily_key(m) -> str:
    '''Changes when daily() or its helpers change. A new WINDOWS or feature() does not need the ticks again.'''
    skip = ('GROUP', 'DESCRIPTION', 'WINDOWS')
    body = [n for n in ast.parse(Path(m.PATH).read_text()).body
            if not (isinstance(n, ast.FunctionDef) and n.name == 'feature') and not isinstance(n, ast.Expr)
            and not (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in skip)]
    return _hash([ast.dump(n) for n in body], entry(m.SOURCE))


def daily_file(m) -> Path:
    return CACHE / f'{m.NAME}_{daily_key(m)}.parquet'


def _one_file(m, e: dict, path: str, date, ticker) -> list:
    t = read_day(e, path)
    parts = [(ticker, t)] if ticker else [(k[0], g.drop('ticker')) for k, g in t.partition_by(['ticker'], as_dict=True, maintain_order=True).items()]
    out = []
    for name, g in parts:
        if g.height:
            x = m.daily(g)
            if x is not None and not isinstance(x, (int, float, np.integer, np.floating)):
                raise ValueError(f'daily(t) must return one number, not {type(x).__name__}')
            out.append((name, date, float(x) if x is not None else None))
    return out


def _chunk(path_py: str, e: dict, rows: list) -> tuple:
    from src.lab.features import load_feature
    m, out, errors = load_feature(path_py), [], []
    for r in rows:
        try:
            out += _one_file(m, e, *r)
        except Exception as ex:                        # one broken file must not stop 100,000 others: counted and shown
            errors.append(f'{Path(r[0]).name}: {type(ex).__name__}: {ex}')
    return out, errors


def try_sample(m, n: int = 5) -> list:
    '''daily() on n files spread over the history, in this process, so an error keeps its line number.'''
    e = entry(m.SOURCE)
    if e['kind'] != 'ticks':
        raise ValueError(f"'{m.SOURCE}' is not tick data. In feature(d) write d.source('{m.SOURCE}', column)")
    ix = index(e)
    return [r for i in np.linspace(0, ix.height - 1, n).astype(int) for r in _one_file(m, e, *ix.row(int(i)))]


def daily(m, log=print) -> pl.DataFrame:
    '''[ticker, date, x] of a tick feature: from the cache, or computed on all the files with several processes.'''
    f = daily_file(m)
    if f.exists():
        return pl.read_parquet(f)
    if not BUILD:
        raise ValueError(f'{m.NAME} reads tick data and is not computed yet: open the page Features and press Test (once)')
    from joblib import Parallel, delayed
    e, t0 = entry(m.SOURCE), clock.time()
    rows = index(e).rows()
    size = max(1, min(400, len(rows) // 24 + 1))
    parts = [rows[i:i + size] for i in range(0, len(rows), size)]
    log(f'      {m.NAME}: {len(rows):,} files of {m.SOURCE}, once for this version of daily()')
    out, errors = [], []
    for k, (o, er) in enumerate(Parallel(n_jobs=-2, return_as='generator_unordered')(delayed(_chunk)(str(m.PATH), e, p) for p in parts), 1):
        out += o
        errors += er
        if k % max(1, len(parts) // 10) == 0:
            log(f'      {k / len(parts):.0%} of the files, {clock.time() - t0:.0f} s')
    if len(errors) > 0.05 * len(rows) or not out:
        raise ValueError(f'daily(t) failed on {len(errors):,} of {len(rows):,} files. First: {errors[0] if errors else "no value"}')
    if errors:
        log(f'      {len(errors)} unreadable files left out. First: {errors[0]}')
    df = (pl.DataFrame(out, schema={'ticker': pl.Utf8, 'date': pl.Date, 'x': pl.Float64}, orient='row')
          .with_columns(pl.when(pl.col('x').is_finite()).then('x')).unique(['ticker', 'date'], keep='first').sort('ticker', 'date'))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name('tmp_' + f.name)
    df.write_parquet(tmp)
    tmp.replace(f)
    return df


def day_values(m, keys: pl.DataFrame) -> pl.Series:
    df = daily(m)
    if not set(df['ticker'].unique()) & set(keys['ticker'].unique()):
        raise ValueError(f'{m.SOURCE} and this dataset have no common stock. Choose another dataset at the top of the page.')
    return keys.join(df.with_columns(pl.col('date').cast(keys.schema['date'])), on=['ticker', 'date'], how='left', maintain_order='left')['x']

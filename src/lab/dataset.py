'''
One dataset, ready for research: features, labels, prices, universe, factor returns and the risk model.

    data/clean/.../{universe}/daily/
        ohlcv/  universe/  features/     made by you with stages 01 to 03 (never written here)
        runs/                            the pipeline runs (read only here)
        lab/                             everything the app writes
            cache/                       labels, risk model: rebuilt when the features change
            ledger.jsonl                 every trial and every look at the holdout
            evaluations/{id}/            one evaluated strategy
            books/{name}/                one portfolio of strategies

THE THREE PERIODS (same rule as stages 05 and 06)

    |============= SEARCH =============|.. gap 37 dates ..|===== HOLDOUT, last 756 labelled dates =====|
      you may look here as often as you like                 locked. Opening it is written in the ledger.

THE RISK MODEL IS SHARED
    The covariance and the clusters of a date depend on the past returns only, not on the strategy. So they are
    computed once (stage 07 code and settings). This is why an evaluation takes seconds and not minutes.
    Stored in factor form: the correlation of 07 is exactly L L' off the diagonal, with 1 on the diagonal
    (K market factors above the Marchenko-Pastur edge). 20 numbers per stock instead of 500.
'''
import importlib
import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from config.constants import EMBARGO_WINDOW, HOLDOUT_DATES
from config.paths import ROOT, get_paths
from src.lab.features import custom_features
from src.lab.panel import Panel
from src.portfolio.factors import STYLES, style_returns
from src.portfolio.weights_backtest import make_price_panel
from src.risk.risk_pipeline import make_returns_panel, pick_rebalance_dates, plan_matrix, plan_rebalances
from src.signals.signal_pipeline import add_dead_flag, add_labels, apply_universe
from src.utils.helpers import file_hash

HORIZONS = [1, 5, 10, 20, 40, 60]
H = 20                                          # the horizon of the selection, as in stage 05


def stage_config(stage: str, name: str) -> dict:
    '''The settings of a pipeline stage, so the app and the pipeline can never disagree.'''
    return dict(getattr(importlib.import_module(f'scripts.pipeline.{stage}'), name))


def datasets() -> dict:
    '''{name: folder} of every dataset that has features (stage 03).'''
    found = sorted((ROOT / 'data' / 'clean').glob('*/*/*/*/features/features.parquet'))
    return {p.parents[2].name: p.parents[1] for p in found}


def _factor_risk(date_str: str, tickers: list, matrix: np.ndarray, cfg: dict) -> dict:
    '''Stage 07 for one date, in factor form: corr = L L' off the diagonal. Checked against the full matrix.'''
    from src.risk.risk_model import estimate_risk_model_for_date
    r = estimate_risk_model_for_date(matrix, tickers, date_str, cfg)
    ev, V = np.linalg.eigh(r['corr_raw'])
    top = ev > r['lambda_max']
    vols = np.sqrt(np.diag(r['cov']))
    corr = r['cov'] / np.outer(vols, vols)
    if top.any():
        noise = ev[~top].mean()
        L = V[:, top] * np.sqrt(ev[top] - noise)
        L = L / np.sqrt((L ** 2).sum(axis=1) + noise)[:, None] * np.sqrt(1.0 - (r['shrinkage'] or 0.0))
        back = L @ L.T
        np.fill_diagonal(back, 1.0)
    if not top.any() or np.abs(back - corr).max() > 1e-6:
        raise ValueError(f'{date_str}: the factor form does not reproduce the covariance of stage 07')
    clusters = np.array([r['cluster_map'].get(i, r['cluster_map'].get(t, -1)) for i, t in enumerate(tickers)], dtype=int)
    return {'date': date_str, 'tickers': tickers, 'vol': vols, 'L': L.astype(np.float32), 'cluster': clusters}


class RiskCache:
    '''Same interface as RiskModelReader (stage 08): get(date) -> (covariance, tickers, clusters).'''

    def __init__(self, file: Path):
        z = np.load(file, allow_pickle=False)
        self.tickers = z['tickers']
        self.dates = [str(d) for d in z['dates']]
        self._pos = {d: i for i, d in enumerate(self.dates)}
        self._z = {k: z[k] for k in ('start', 'who', 'vol', 'L', 'cluster')}

    def raw(self, date_str: str):
        i, z = self._pos[date_str], self._z
        s = slice(z['start'][i], z['start'][i + 1])
        return z['who'][s], z['vol'][s], z['L'][s].astype(float), z['cluster'][s]

    def get(self, date_str: str):
        who, vol, L, cl = self.raw(date_str)
        cov = L @ L.T
        np.fill_diagonal(cov, 1.0)
        names = self.tickers[who].tolist()
        return cov * np.outer(vol, vol), names, dict(zip(names, cl.tolist()))

    def book_vol(self, date_str: str, weights: dict) -> float:
        '''Predicted annual volatility of a book {ticker: weight}.'''
        who, vol, L, _ = self.raw(date_str)
        x = np.array([weights.get(t, 0.0) for t in self.tickers[who]]) * vol
        f = L.T @ x
        return float(np.sqrt(max(f @ f + (x ** 2 * (1 - (L ** 2).sum(axis=1))).sum(), 0.0)))

    @staticmethod
    def save(file: Path, rows: list, tickers: np.ndarray):
        K = max(r['L'].shape[1] for r in rows)
        pos = {t: i for i, t in enumerate(tickers)}
        np.savez(file, dates=np.array([r['date'] for r in rows]), tickers=np.asarray(tickers, dtype=str),
                 start=np.cumsum([0] + [len(r['tickers']) for r in rows]),
                 who=np.concatenate([[pos[t] for t in r['tickers']] for r in rows]).astype(np.int32),
                 vol=np.concatenate([r['vol'] for r in rows]), cluster=np.concatenate([r['cluster'] for r in rows]),
                 L=np.concatenate([np.pad(r['L'], ((0, 0), (0, K - r['L'].shape[1]))) for r in rows]))


class Dataset:
    '''Everything is loaded at first use and kept.'''

    def __init__(self, name: str, folder: "Path | None" = None, holdout_dates: int = HOLDOUT_DATES):
        self.name = name
        self.base = Path(folder) if folder else datasets().get(name, get_paths(universe=name).clean_base)
        self.features_file = self.base / 'features' / 'features.parquet'
        self.ohlcv_file = self.base / 'ohlcv' / 'ohlcv.parquet'
        self.universe_file = self.base / 'universe' / 'universe.parquet'
        self.runs = self.base / 'runs'
        # QAL_LAB_DIR: write somewhere else (tests, a trial of the app) so the real ledger stays clean
        alt = os.environ.get('QAL_LAB_DIR')
        self.lab = Path(alt) / name if alt else self.base / 'lab'
        self.holdout_dates = holdout_dates
        for f in (self.features_file, self.ohlcv_file):
            if not f.exists():
                raise FileNotFoundError(f'{name}: {f.name} is missing. Run the stages 01 to 03 first (Guide, "Data").')

    @cached_property
    def lf(self) -> pl.LazyFrame:
        '''The features. NaN and inf become missing. mom252_21 is added when stage 03 was run before it existed.'''
        lf = pl.scan_parquet(self.features_file).sort('ticker', 'date')
        sch = lf.collect_schema()
        lf = lf.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c, t in sch.items() if t.is_float()])
        if 'mom252_21' not in sch.names():
            lf = lf.with_columns(pl.col('logret').shift(21).rolling_sum(231).over('ticker').alias('mom252_21'))
        return lf

    @cached_property
    def custom(self) -> tuple:
        return custom_features()

    @property
    def universe(self) -> "pl.LazyFrame | None":
        return pl.scan_parquet(self.universe_file) if self.universe_file.exists() else None

    def panel(self, until=None) -> Panel:
        '''The object d of a strategy. until: keep the dates up to this one (used by the look-ahead test).'''
        lf = self.lf if until is None else self.lf.filter(pl.col('date') <= until)
        return Panel(lf, self.custom[0], self.universe)

    # ---- the disk cache
    @cached_property
    def stamp(self) -> str:
        '''Changes when the features or the universe change: a stale cache is never used.'''
        files = [self.features_file] + ([self.universe_file] if self.universe_file.exists() else [])
        return '-'.join(file_hash(f).split(':')[-1][:10] for f in files)

    def _cached(self, what: str, make, ext: str = 'parquet') -> Path:
        f = self.lab / 'cache' / f'{what}_{self.stamp}.{ext}'
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name('tmp_' + f.name)
            make(tmp)
            tmp.replace(f)                              # a stopped build never leaves a half file
        return f

    @cached_property
    def labels(self) -> pl.DataFrame:
        '''[ticker, date, fwdret{h}, investable], one row per row of the features. Same labels as stage 04.'''
        def make(f):
            lf = add_dead_flag(self.lf.select('ticker', 'date', 'open_adj', 'close', 'logret'))
            lf, cols = add_labels(lf, HORIZONS, terminal=True)
            df = lf.select(['ticker', 'date'] + cols).collect().sort('ticker', 'date')
            if self.universe is not None:
                ok, _ = apply_universe(df.select('ticker', 'date').lazy(), self.universe_file)
                df = df.join(ok.with_columns(pl.lit(True).alias('investable')).collect(), on=['ticker', 'date'], how='left',
                             maintain_order='left').with_columns(pl.col('investable').fill_null(False))
            else:
                df = df.with_columns(pl.lit(True).alias('investable'))
            df.write_parquet(f)
        return pl.read_parquet(self._cached('labels', make))

    @cached_property
    def periods(self) -> dict:
        '''{first, train_end, holdout_start, last}: python dates.'''
        d = self.labels.filter(pl.col(f'fwdret{H}').is_not_null())['date'].unique().sort().to_list()
        gap = (H + 1) + EMBARGO_WINDOW
        if len(d) <= self.holdout_dates + gap + 100:
            raise ValueError(f'{self.name}: {len(d)} labelled dates are too few for a holdout of {self.holdout_dates}')
        return {'first': d[0], 'train_end': d[-self.holdout_dates - gap], 'holdout_start': d[-self.holdout_dates], 'last': d[-1]}

    # ---- prices, factors, risk
    @cached_property
    def prices(self):
        return make_price_panel(self.ohlcv_file, self.features_file)

    @cached_property
    def styles(self) -> pd.DataFrame:
        '''Daily return of the four style factors and of the market.'''
        def make(f):
            cols = ['date', 'ticker'] + [v[0] for v in STYLES.values()]
            s = pd.DataFrame(style_returns(self.prices, self.lf.select(cols).collect()), index=pd.to_datetime(self.prices.dates))
            s.rename_axis('date').reset_index().to_parquet(f)
        return pd.read_parquet(self._cached('styles', make)).set_index('date')

    @cached_property
    def rebalance_dates(self) -> list:
        return self.risk.dates

    @cached_property
    def risk(self) -> RiskCache:
        def make(f):
            from joblib import Parallel, delayed
            cfg = stage_config('07_estimate_risk_model', 'RISK_CONFIG')
            panel = make_returns_panel(self.lf.select('date', 'ticker', 'logret').collect())
            days = pick_rebalance_dates([d.astype(object) for d in panel.dates], cfg['rebalance_freq'])
            plans, _ = plan_rebalances(panel, days, cfg['lookback_window'], cfg['min_obs'], cfg['min_assets'])
            print(f'risk model: {len(plans)} dates, once for this dataset', flush=True)
            rows = Parallel(n_jobs=-2, verbose=0)(
                delayed(_factor_risk)(p.date_str, *plan_matrix(panel, p), cfg) for p in plans)
            RiskCache.save(f, rows, panel.tickers)
        return RiskCache(self._cached('risk', make, 'npz'))

    @cached_property
    def by_date(self) -> dict:
        '''{'beta': {date: {ticker: x}}, style: ...} on the rebalance dates: what stage 08 removes from the book.'''
        feats = {'beta': 'beta252', **{s: v[0] for s, v in STYLES.items()}}
        want = pl.Series(self.rebalance_dates).str.to_date('%Y-%m-%d')
        df = self.lf.select(['date', 'ticker'] + sorted(set(feats.values()))).collect().filter(pl.col('date').is_in(want.to_list()))
        out = {k: {} for k in feats}
        for (d,), g in df.partition_by(['date'], as_dict=True).items():
            names = g['ticker'].to_list()
            for k, c in feats.items():
                out[k][d.isoformat()] = {t: v for t, v in zip(names, g[c].to_list()) if v is not None}
        return out

    def info(self) -> dict:
        '''Numbers for the page header. Fast: no cache is built.'''
        a = self.lf.select(pl.col('date').min().alias('a'), pl.col('date').max().alias('b'), pl.col('ticker').n_unique().alias('n'),
                           pl.len().alias('rows')).collect().row(0, named=True)
        return {'first': str(a['a']), 'last': str(a['b']), 'stocks': a['n'], 'rows': a['rows'],
                'universe_file': self.universe_file.exists(), 'ready': bool(list((self.lab / 'cache').glob('risk_*.npz')))}


def read_json(f: Path, default=None):
    return json.loads(Path(f).read_text()) if Path(f).exists() else default

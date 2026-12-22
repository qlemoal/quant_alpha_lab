'''
Read-only loaders for the dashboard (app/dashboard.py).

The dashboard computes nothing new: it reads what the pipeline already wrote in runs/{run_id}/.
The one exception is the Sortino ratio, taken from the daily net returns of 09 (it is not in metrics.json).
Everything here is plain pandas, so an agent or a test can call it without Streamlit.

    datasets()                    {'SYNTH': .../runs, 'SYNTH_NL': .../runs, ...}
    runs_table(runs_dir, period)  one row per run: Sharpe, range, Sortino, drawdown, costs, alpha
    returns(run, period)          daily returns of 09, cut to the period
'''
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.paths import ROOT
from src.evaluation.trials import earlier_trials, holdout_looks
from src.portfolio.weights_backtest import TRADING_DAYS

# metrics.json keys -> words for people
PERIODS = {'Search': 'pre_holdout', 'Holdout': 'holdout', 'Full': 'full'}


def datasets(root: Path = ROOT) -> dict:
    '''{universe name: runs folder} for every dataset that has at least one run.'''
    found = sorted(Path(root, 'data', 'clean').glob('*/*/*/*/runs'))
    return {p.parent.parent.name: p for p in found if any(p.iterdir())}


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def signals_config(run: Path) -> dict:
    return _json(run / 'signals' / 'config.json') or {}


def kind(run: Path) -> str:
    '''research / walk-forward / benchmark (cheat, placebo: the answer is known) / dev (tests, drafts).'''
    name, cfg = run.name, signals_config(run)
    if cfg.get('cheat') or cfg.get('placebo') or 'cheat' in name or 'placebo' in name:
        return 'benchmark'
    if '_dev' in name or '_test' in name:
        return 'dev'
    if '_wf' in name:
        return 'walk-forward'
    return 'research'


def last_stage(run: Path) -> str:
    stages = ['signals', 'signal_eval', 'en_scores', 'risk_model', 'weights', 'backtest']
    done = [s for s in stages if (run / s).is_dir()]
    return done[-1] if done else '—'


def resolve_period(run: Path, period: str) -> str:
    '''The period asked for, or 'full' when the run has no metrics for it.
    Walk-forward runs have no search period: every year they report is already out-of-sample.'''
    m = _json(run / 'backtest' / 'metrics.json') or {}
    return period if (m.get(period) or {}).get('sharpe') is not None else 'full'   # same test as 09


def metrics(run: Path, period: str = 'pre_holdout') -> dict:
    return (_json(run / 'backtest' / 'metrics.json') or {}).get(resolve_period(run, period)) or {}


def returns(run: Path, period: str = 'full') -> pd.DataFrame:
    '''Daily returns of 09 (net_ret, gross_ret, long_ret, short_ret, cost, market_ret), date index, cut to the period.'''
    f = run / 'backtest' / 'returns.parquet'
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    m = metrics(run, period)
    if m.get('start') and m.get('end'):
        df = df.loc[m['start']:m['end']]
    return df


def sharpe(net: pd.Series) -> float:
    '''Annualised mean / std of daily returns (as in 09).'''
    sd = net.std(ddof=1)
    return float(net.mean() / sd * np.sqrt(TRADING_DAYS)) if len(net) > 2 and sd > 0 else np.nan


def sortino(net: pd.Series) -> float:
    '''Annualised mean / downside deviation (target 0, the mean over ALL days, as for the Sharpe).'''
    down = np.sqrt((np.minimum(net, 0) ** 2).mean())
    return float(net.mean() / down * np.sqrt(TRADING_DAYS)) if len(net) > 2 and down > 0 else np.nan


def drawdown(net: pd.Series) -> pd.Series:
    wealth = (1 + net).cumprod()
    return wealth / np.maximum(wealth.cummax(), 1.0) - 1


def runs_table(runs_dir: Path, period: str = 'pre_holdout') -> pd.DataFrame:
    rows = []
    for run in sorted((p for p in Path(runs_dir).iterdir() if p.is_dir()), reverse=True):
        m = metrics(run, period)
        # in the holdout, the range is widened for every look at the holdout (trials.py)
        lo, hi = m.get('sharpe_range_all_looks') or m.get('sharpe_ci95') or (np.nan, np.nan)
        alpha = m.get('alpha_regression') or {}           # after the market only
        falpha = m.get('factor_regression') or {}         # after market + known factors (momentum, low vol, ...)
        net = returns(run, period).get('net_ret', pd.Series(dtype=float))
        rows.append({
            'run': run.name, 'kind': kind(run), 'origin': signals_config(run).get('origin', 'you'),
            'last stage': last_stage(run), 'period': resolve_period(run, period) if m else '—',
            'Sharpe': m.get('sharpe', np.nan), 'low': lo, 'high': hi,
            'Sortino': sortino(net) if len(net) else np.nan,
            'return/yr': m.get('ann_return', np.nan), 'vol/yr': m.get('ann_vol', np.nan),
            'max DD': m.get('max_drawdown', np.nan), 'Calmar': m.get('calmar', np.nan),
            'cost/yr': m.get('cost_ann', np.nan),
            'Sharpe 2× cost': (m.get('sharpe_vs_cost_multiplier') or {}).get('2x', np.nan),
            'alpha/yr': alpha.get('alpha_ann', np.nan), 'alpha t': alpha.get('alpha_t', np.nan),
            'factor alpha/yr': falpha.get('alpha_ann', np.nan), 'factor alpha t': falpha.get('alpha_t', np.nan),
            'years': m.get('years', np.nan),
        })
    return pd.DataFrame(rows)


def yearly(run: Path) -> pd.DataFrame:
    return pd.DataFrame(_json(run / 'backtest' / 'yearly.json') or [])


def factor_loadings(run: Path, period: str) -> pd.DataFrame:
    fr = metrics(run, period).get('factor_regression') or {}
    return pd.DataFrame(fr.get('loadings') or {}).T


def signal_eval(run: Path, name: str) -> pd.DataFrame:
    f = run / 'signal_eval' / f'{name}.parquet'
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def signal_report(run: Path) -> dict:
    return _json(run / 'signal_eval' / 'signal_report.json') or {}


def search_effort(runs_dir: Path) -> "tuple[int, int]":
    '''(distinct signals ever tried, holdout looks) over ALL runs of the dataset: the size of the search so far.'''
    last = '9999-12-31_all'                      # a run_id dated after every run, so every run counts as earlier
    n_signals, _ = earlier_trials(runs_dir, last)
    return n_signals, holdout_looks(runs_dir, last) - 1


def stage_config(run: Path, stage: str) -> dict:
    '''runs/{run}/{stage}/config.json, or {}.'''
    return _json(run / stage / 'config.json') or {}


def weights_diag(run: Path) -> pd.DataFrame:
    '''One row per rebalance date (08): gross, exposures, ex-ante vol, beta, turnover, ...'''
    f = run / 'weights' / 'weights_diag.parquet'
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def weights_on(run: Path, date) -> pd.DataFrame:
    '''The book of one rebalance date: ticker, score, cluster_id, raw_weight, capped_weight, weight.'''
    return pd.read_parquet(run / 'weights' / 'weights.parquet', filters=[('date', '==', pd.Timestamp(date))])


def strategies(folder: Path = ROOT / 'strategies') -> pd.DataFrame:
    '''One row per strategy file: its prior, or the reason the file is refused.'''
    from src.signals.strategy import load_strategy
    rows = []
    for f in sorted(folder.glob('*.py')):
        try:
            m = load_strategy(f)
            rows.append({'strategy': m.NAME, 'family': m.FAMILY, 'sign': m.SIGN, 'intuition': m.INTUITION,
                         'reference': m.REFERENCE, 'code': m.CODE_HASH})
        except Exception as e:                       # a broken file is shown, not hidden
            rows.append({'strategy': f.stem, 'intuition': f'REFUSED: {e}'})
    return pd.DataFrame(rows)

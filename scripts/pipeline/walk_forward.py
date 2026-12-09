'''
===============================================
Walk-forward: redo the whole research every year
===============================================

QUESTION ANSWERED
    "If I had run this research process every January, with only the past, what would I have earned?"

    run_experiment.py : ONE selection, ONE model, ONE 3-year test
    walk_forward.py   : every test year gets its own selection (05 rules) and its own model (06 rules)

         train (all the past)                     gap   test year
         |===================================|....|2020|
         |========================================|....|2021|
         |=============================================|....|2022|      ... the test years are glued together

    gap = the same 37 dates as between search and holdout: no training label reaches the test year.
    The glued scores then go through 07, 08, 09 as usual (the risk model already uses the past only).
    A year in which no signal is admitted: the book goes to cash.

WHAT IT DOES NOT FIX
    The candidate list, the priors and the knobs were chosen by a person who knows the whole history.
    The last test years are also the holdout of the normal run: this run counts as one more holdout look.

ML MODELS (--model ols, enet, gbm or mlp; see src/models/ml_signal.py)
    No 05 gates and no families: ALL signals of the base run go into the model, which must regularize itself.
    Every family then counts as intended, so 08 removes no style (beta and clusters are still removed);
    the factor regression of 09 shows which styles the model bet on.

USAGE (after stages 04 and 05 of the base run)
    python scripts/pipeline/walk_forward.py --date D --tag T                     (family Elastic Net, as 05 + 06)
    python scripts/pipeline/walk_forward.py --date D --tag T --model gbm         (one ML model)
    python scripts/research/compare_models.py --date D --tag T                   (all of them side by side)
OUTPUT
    a new run folder {date}_{tag}_wf (or {date}_{tag}_wf_{model}) with en_scores, en_model, risk_model, weights, backtest.
    In the 09 table, the HOLDOUT column is the whole glued test period.
'''

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl

from config.constants import EMBARGO_WINDOW, TRADING_DAYS
from config.paths import get_paths, run_id_from_args
from src.evaluation.signals.bootstrap import bootstrap_test_table
from src.evaluation.signals.ic.core import compute_ic
from src.evaluation.signals.selection import SelectionConfig, apply_gates
from src.evaluation.trials import earlier_trials
from src.models.elastic_net_combiner import (build_cpcv_idx, build_design_matrix, combined_score_column,
                                             fit_elastic_net_combiner)
from src.models.family_combiner import add_family_scores, family_column, group_by_family
from src.models import ml_signal
from src.signals.priors import priors_table
from src.utils import console as out
from src.utils.console import num

PIPE = ROOT / 'scripts' / 'pipeline'


def select(train: pl.DataFrame, signals: list, meta: dict, label: str, horizon: int, cfg: SelectionConfig) -> list:
    '''The three gates of stage 05 on the training dates only.'''
    ic = {}
    for s in signals:
        d = compute_ic(train.lazy(), s, label).collect()
        ic[s] = (d['date'].to_list(), d['ic'].to_numpy())
    boot = bootstrap_test_table(ic, {s: (meta[s] or {}).get('sign') for s in signals}, horizon,
                                n_boot=cfg.n_boot, seed=cfg.boot_seed)
    table = apply_gates([{'signal': s, **(meta[s] or {}), **boot['signals'][s]} for s in signals], cfg)
    return table.filter(pl.col('selected'))['signal'].to_list()


def fit_and_score(train: pl.DataFrame, test: pl.DataFrame, meta: dict, label: str, horizon: int, en: dict) -> pl.DataFrame:
    '''The family Elastic Net of stage 06, fitted on `train`, scores on `test`. meta: admitted signals only.'''
    fam = group_by_family(meta)
    cols = [family_column(f) for f in fam]
    panel = build_design_matrix(add_family_scores(train.lazy(), fam), cols, fwdret_col=label)
    dates = panel['date'].to_numpy()
    purge = horizon + 1
    folds = build_cpcv_idx(dates, np.unique(dates), en['n_blocks'], en['n_test_blocks'], purge, purge + EMBARGO_WINDOW)
    fit = fit_elastic_net_combiner(panel, cols, label, folds, l1_ratio_grid=en['family_l1_grid'], target=en['target'],
                                   compute_oof=False, positive=True, one_se=True)
    if not np.any(np.abs(fit['model'].coef_) > 1e-9):
        return test.select('date', 'ticker', pl.lit(0.0).alias('combined_score'))
    return (combined_score_column(add_family_scores(test.lazy(), fam), fit, use_oof=False)
            .select('date', 'ticker', 'combined_score').collect())


def stage(script: str, date: str, tag: str) -> None:
    sys.stdout.flush()
    r = subprocess.run([sys.executable, str(PIPE / script), '--date', date, '--tag', tag], cwd=ROOT,
                       env={**os.environ, 'PYTHONPATH': str(ROOT)})
    if r.returncode:
        raise SystemExit(f'{script} failed')


def close_flat_dates(weights_file: Path, score_dates: list, rebalance_dates: list) -> int:
    '''08 skips a date without a view. Holding the old book would be wrong: write a zero target, so 09 sells it.'''
    w = pl.read_parquet(weights_file)
    have = set(w['date'].cast(pl.Utf8).to_list())
    flat = [d for d in rebalance_dates if d not in have and d in score_dates]
    if flat:
        rows = pl.concat([w.head(1)] * len(flat)).with_columns(
            pl.Series('date', flat).cast(w.schema['date'], strict=True) if w.schema['date'] == pl.Utf8
            else pl.Series('date', flat).str.to_date('%Y-%m-%d'), pl.lit(0.0).alias('weight'))
        pl.concat([w, rows]).sort(['date', 'ticker']).write_parquet(weights_file)
    return len(flat)


def main(date: str, tag: str, min_train_years: float, model: str = 'family_en') -> None:
    base, wf_tag = run_id_from_args(date, tag), f'{tag}_wf' + ('' if model == 'family_en' else f'_{model}')
    cfg, wf = get_paths(run_id=base), get_paths(run_id=run_id_from_args(date, wf_tag))
    sel0 = json.loads((cfg.stage_dir('signal_eval') / 'selected_signals.json').read_text())
    label, horizon = sel0['fwd_ret_col'], sel0['horizon']
    en = importlib.import_module('scripts.pipeline.06_fit_combiner').EN_CONFIG      # the same knobs as stage 06

    out.stage('WF', 'Walk-forward', 'If I had run this research every year with only the past, what would I have earned?')
    df = pl.read_parquet(cfg.stage_dir('signals') / 'signals.parquet')
    signals = [c for c in df.columns if c not in ('date', 'ticker') and not c.startswith('fwdret')]
    meta = priors_table(signals)
    sel_cfg = SelectionConfig(n_trials_extra=earlier_trials(cfg.clean_base / 'runs', base)[0])
    dates = df['date'].unique().sort().to_list()
    gap = (horizon + 1) + EMBARGO_WINDOW
    years = [y for y in sorted({d.year for d in dates})
             if sum(d.year < y for d in dates) - gap >= min_train_years * TRADING_DAYS]
    if not years:
        raise SystemExit('history too short: lower --min_train_years')
    out.info('run', wf.run_id)
    out.info('model', 'family Elastic Net on the signals admitted by the 05 gates' if model == 'family_en'
             else f'{model} on all {len(signals)} signals (no gates, no families)')
    out.info('test years', f'{years[0]} to {years[-1]} ({len(years)} refits), at least {min_train_years:g} years of past each')

    out.step(1, 2, 'For every test year: select and fit on the past, score the year',
             f'the past ends {gap} dates before the year, so no training label reaches into it')
    parts, log = [], []
    for y in years:
        i0 = next(i for i, d in enumerate(dates) if d.year == y)
        train = df.filter(pl.col('date') <= dates[i0 - gap])
        test = df.filter(pl.col('date').dt.year() == y)
        info = {}
        if model == 'family_en':
            kept = select(train, signals, meta, label, horizon, sel_cfg)
            scored = (fit_and_score(train, test, {k: meta[k] for k in kept}, label, horizon, en) if kept
                      else test.select('date', 'ticker', pl.lit(0.0).alias('combined_score')))
        else:
            kept = signals
            scored, info = ml_signal.fit_and_score(model, train, test, signals, label, horizon)
        parts.append(scored)
        ic = compute_ic(scored.join(test.select('date', 'ticker', label), on=['date', 'ticker']).lazy(),
                        'combined_score', label).collect()['ic'].drop_nulls().drop_nans()
        log.append({'year': y, 'train_end': str(dates[i0 - gap]), 'kept': kept, 'ic': float(ic.mean()) if len(ic) else None,
                    **info})
        what = (f'kept {len(kept)}: {", ".join(kept) or "none (cash)"}' if model == 'family_en'
                else f'setting {info["params"] or "none"}')
        out.info(str(y), f'train to {dates[i0 - gap]}, IC {num(log[-1]["ic"], "+.3f")}, {what}')

    scores = pl.concat(parts).with_columns(pl.lit('walk_forward').alias('period'))
    admitted = sorted({s for r in log for s in r['kept']})
    if not admitted:
        out.fail('no signal was admitted in any year')
        return
    for st in ('en_scores', 'en_model'):
        wf.stage_dir(st).mkdir(parents=True, exist_ok=True)
    scores.write_parquet(wf.stage_dir('en_scores') / 'en_scores.parquet')
    (wf.stage_dir('en_model') / 'model.json').write_text(json.dumps({
        'run_id': wf.run_id, 'model': model, 'walk_forward': log, 'admitted_signals': admitted, 'horizon': horizon,
        'holdout_start': str(scores['date'].min())}, indent=2))

    out.step(2, 2, 'Risk model, weights and backtest on the glued scores (stages 07, 08, 09)')
    stage('07_estimate_risk_model.py', date, wf_tag)
    stage('08_construct_weights.py', date, wf_tag)
    summary = json.loads((wf.stage_dir('risk_model') / 'summary.json').read_text())
    n = close_flat_dates(wf.stage_dir('weights') / 'weights.parquet', [str(d) for d in scores['date'].unique()],
                         [e['date'] for e in (summary['per_date'] if isinstance(summary, dict) else summary)])
    if n:
        out.note(f'{n} rebalance dates without a view: the target is cash')
    stage('09_run_backtest.py', date, wf_tag)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Walk-forward: select and fit again every year')
    ap.add_argument('--date', required=True, help='date of the base run')
    ap.add_argument('--tag', required=True, help='tag of the base run (its signals are used)')
    ap.add_argument('--min_train_years', type=float, default=4.0, help='years of past needed before the first test year')
    ap.add_argument('--model', default='family_en', choices=['family_en'] + list(ml_signal.MODELS),
                    help='family_en = stages 05 + 06 every year; or an ML model on all signals')
    a = ap.parse_args()
    main(a.date, a.tag, a.min_train_years, a.model)

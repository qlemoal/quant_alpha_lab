'''
===============================================
Compare the walk-forward of several models
===============================================

QUESTION ANSWERED
    "Out of sample, year after year, does a flexible model (trees, neural net) beat the simple ones, after costs?"

    python scripts/research/compare_models.py --date D --tag T                       (runs what is missing, then compares)
    python scripts/research/compare_models.py --date D --tag T --models family_en ols gbm

WHAT IS PRINTED, per model (all numbers on the glued test years of the walk-forward)
    OOS IC        mean daily rank IC of the score, t and p_RW (studentized block bootstrap, ONE Romano-Wolf family
                  over the models: the best of 5 models is lucky by construction)
    net Sharpe    after costs, with its 95% range; and at 2x costs
    alpha         annual alpha after the style factors of 09, and its t: what is NOT momentum, low vol, ...

READ IT WELL
    Every model is a trial. Pick the winner on this table and the winner's numbers are biased upwards: the p_RW
    column corrects the IC for that; the Sharpe is not corrected.
'''

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import polars as pl

from config.paths import get_paths, run_id_from_args
from src.evaluation.signals.bootstrap import bootstrap_test_table
from src.evaluation.signals.ic.core import compute_ic
from src.models.ml_signal import MODELS
from src.utils import console as out
from src.utils.console import num

ALL = ['family_en'] + list(MODELS)


def run_dir(date: str, tag: str, model: str):
    return get_paths(run_id=run_id_from_args(date, f'{tag}_wf' + ('' if model == 'family_en' else f'_{model}')))


def main(a) -> None:
    base = get_paths(run_id=run_id_from_args(a.date, a.tag))
    sel = json.loads((base.stage_dir('signal_eval') / 'selected_signals.json').read_text())
    label, horizon = sel['fwd_ret_col'], sel['horizon']
    for m in a.models:
        if not (run_dir(a.date, a.tag, m).stage_dir('backtest') / 'metrics.json').exists():
            from scripts.pipeline.walk_forward import main as walk_forward
            walk_forward(a.date, a.tag, a.min_train_years, m)

    out.stage('CMP', 'Compare models', 'Out of sample, year after year: does a flexible model beat the simple ones?')
    labels = pl.read_parquet(base.stage_dir('signals') / 'signals.parquet', columns=['date', 'ticker', label])
    ic, metrics = {}, {}
    for m in a.models:
        d = run_dir(a.date, a.tag, m)
        s = pl.read_parquet(d.stage_dir('en_scores') / 'en_scores.parquet').join(labels, on=['date', 'ticker'])
        x = compute_ic(s.lazy(), 'combined_score', label).collect().drop_nulls('ic')
        ic[m] = (x['date'].to_list(), x['ic'].to_numpy())
        metrics[m] = json.loads((d.stage_dir('backtest') / 'metrics.json').read_text())['holdout']
    boot = bootstrap_test_table(ic, {m: 1 for m in a.models}, horizon)['signals']

    print()
    print(out.INDENT + f'{"model":>10s}{"OOS IC":>9s}{"t":>6s}{"p_RW":>7s}{"net Sharpe":>12s}{"95% range":>17s}'
                       f'{"at 2x cost":>12s}{"alpha/yr":>10s}{"t":>6s}')
    for m in a.models:
        b, h = boot[m], metrics[m]
        lo, hi = h['sharpe_ci95']
        fr = h.get('factor_regression') or {}
        print(out.INDENT + f'{m:>10s}{num(b["mean_ic"], "+.4f"):>9s}{num(b["t"], "+.1f"):>6s}{num(b["p_rw"], ".3f"):>7s}'
              f'{num(h["sharpe"], "+.2f"):>12s}{"[" + num(lo, "+.2f") + ", " + num(hi, "+.2f") + "]":>17s}'
              f'{num(h["sharpe_vs_cost_multiplier"]["2x"], "+.2f"):>12s}'
              f'{num((fr.get("alpha_ann") or float("nan")) * 100, "+.1f"):>9s}%{num(fr.get("alpha_t"), "+.1f"):>6s}')
    out.note('family_en = the 05 gates + the family Elastic Net. ML models get ALL signals and no style removal.')
    out.note('every model is a trial: p_RW corrects the IC for picking the best; the Sharpe columns are not corrected')
    rows = [{'model': m, 'oos_ic': boot[m]['mean_ic'], 't': boot[m]['t'], 'p_rw': boot[m]['p_rw'],
             'sharpe': metrics[m]['sharpe'], 'sharpe_2x': metrics[m]['sharpe_vs_cost_multiplier']['2x'],
             'alpha_ann': (metrics[m].get('factor_regression') or {}).get('alpha_ann')} for m in a.models]
    path = base.stage_dir('signal_eval') / 'profiles' / 'model_comparison.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)
    out.done({'table': path})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Walk-forward of several models, side by side')
    ap.add_argument('--date', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--models', nargs='+', default=ALL, choices=ALL)
    ap.add_argument('--min_train_years', type=float, default=4.0)
    main(ap.parse_args())

'''
===============================================
Phase 05b: Are the admitted signals robust?
===============================================

QUESTION ANSWERED
    "Does each admitted signal survive a small change of its recipe, and at which horizon does it predict best?"

    admitted signals (05) ──┬─> [1] one change at a time: window, transform, 1-day delay, half the dates, half the stocks
                            └─> [2] horizons 1, 5, 10, 20 days: one luck test over all signals x horizons

It can only REJECT. It never changes the selection of 05: run_experiment.py adds a line to the final checklist.
The rules are in src/evaluation/signals/robustness.py. Only the search period is read.

OUTPUTS  {clean_base}/runs/{run_id}/signal_eval/
    robustness.parquet, horizons.parquet, robustness.json ({signal: passed})
'''

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import polars as pl

from config.paths import get_paths, run_id_from_args
from src.evaluation.signals.robustness import horizon_table, robustness_table, signal_verdicts
from src.utils import console as out
from src.utils.console import num


def main(date: str, tag: str = 'default'):
    run_id = run_id_from_args(date, tag)
    cfg = get_paths(run_id=run_id)
    ev = cfg.stage_dir('signal_eval')
    sel = json.loads((ev / 'selected_signals.json').read_text())
    sig_cfg = json.loads((cfg.stage_dir('signals') / 'config.json').read_text())
    out.stage('05b', 'Robustness of the admitted signals', 'Does each signal survive a small change of its recipe?')
    out.info('run', run_id)

    train_end = pl.lit(sel['train_end'][:10]).str.to_date('%Y-%m-%d')
    signs = {k: m['sign'] for k, m in sel['signal_meta'].items() if m}      # only signals with a prior
    specs = [tuple(s) for s in sig_cfg['signal_specs'] if f'{s[0]}_{s[1]}' in signs]
    panel = pl.scan_parquet(cfg.stage_dir('signals') / 'signals.parquet').filter(pl.col('date') <= train_end).collect()
    if not specs:
        out.note('no admitted signal with a prior and a window: nothing to test')
        (ev / 'robustness.json').write_text('{}')
        return

    out.step(1, 2, 'Change one thing at a time',
             'real effects change slowly with a parameter; a spike at one value is luck. '
             'A variant must keep 50% of the IC. Half of the data below 0 is a warning only (noisy)')
    ohlcv = pl.scan_parquet(cfg.ohlcv_file).filter(pl.col('date') <= train_end).collect()
    table = robustness_table(panel, ohlcv, specs, signs, sel['fwd_ret_col'])
    table.write_parquet(ev / 'robustness.parquet')
    verdict = signal_verdicts(table)
    for (signal,), g in table.group_by(['signal'], maintain_order=True):
        print()
        out.info(signal, f'IC {num(g["base_ic"][0], "+.3f")}')
        for (test,), t in g.group_by(['test'], maintain_order=True):
            flag = 'ok' if t['passed'].all() else ('WEAK (warning)' if test.startswith('half') else 'FRAGILE')
            print(out.INDENT + f'  {test:13s}' + '  '.join(f'{v} {num(ic, "+.3f")}' for v, ic in zip(t['variant'], t['ic']))
                  + f'   {flag}')
    print()
    for k, ok in verdict.items():
        out.verdict(ok, f'{k}: ' + ('robust' if ok else 'fragile, see its lines above'))
    out.note('a pass is weak evidence: neighbour windows are nearly the same column. The luck test is stage 05')

    out.step(2, 2, 'Which horizon does each signal predict best?',
             'all signals x horizons are tested as ONE family (Romano-Wolf), so looking at several horizons is paid for')
    hor = horizon_table(panel, list(verdict), signs, sorted(sig_cfg['horizons']))
    hor.write_parquet(ev / 'horizons.parquet')
    out.table(['signal', 'days', 'IC', 'IC per day', 't', 'p RW'],
              [[r['signal'][:28], r['horizon'], num(r['ic'], '+.3f'), num(r['ic_per_day'], '+.4f'),
                num(r['t'], '+.1f'), num(r['p_rw'], '.3f')] for r in hor.iter_rows(named=True)],
              [-28, 5, 8, 11, 6, 7])
    out.note('a horizon is a choice to fix BEFORE a run (--horizon of 05). Picking the best line here and re-testing on '
             'the same data is one more trial. Short horizons also trade more and cost more.')
    (ev / 'robustness.json').write_text(json.dumps(verdict, indent=2))
    out.done({'robustness': ev / 'robustness.json'}, f'python scripts/pipeline/06_fit_combiner.py --date {date} --tag {tag}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Robustness of the admitted signals')
    ap.add_argument('--date', required=True, help='run date, YYYY-MM-DD')
    ap.add_argument('--tag', default='default', help='run tag')
    a = ap.parse_args()
    main(a.date, a.tag)

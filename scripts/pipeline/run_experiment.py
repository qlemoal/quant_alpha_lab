'''
===============================================
Run One Experiment: stages 04 to 09
===============================================

WHAT IT DOES
    Stages 01 to 03 prepare the data. You run them once, by hand (01 downloads, 02 cleans, 03 builds the features).
    This script runs the EXPERIMENT: stages 04 to 09, from the signals to the backtest, under one run_id.
    Change a signal, a parameter or the tag, and run it again.
    It runs the stage scripts one after the other. Each phase is a normal script that you can also run by hand.
    Before a phase starts, the runner checks that the files this phase reads exist.
    If a phase fails, the runner stops. Later phases do not run on stale inputs.

THE PIPELINE

    04  generate signals        features.parquet, ohlcv.parquet  ->  signals/
     |
    05  evaluate signals        signals/                         ->  signal_eval/   (IC, FDR, selection)
     |
    05b robustness              signals/, ohlcv                  ->  signal_eval/   (one change at a time, horizons)
     |
    06  fit the combiner        signals/, signal_eval/           ->  en_scores/, en_model/
     |
    07  estimate risk model     en_scores/, features.parquet     ->  risk_model/
     |
    08  construct weights       en_scores/, risk_model/          ->  weights/
     |
    09  run the backtest        weights/, ohlcv, features        ->  backtest/      (judge the HOLDOUT block)

    Every stage folder is {clean_base}/runs/{run_id}/{stage}/, with run_id = {date}_{tag}.

USAGE
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default                 # stages 04 to 09
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default --from 07      # from stage 07 to the end
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default --only 09      # one stage
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default --check         # inputs only, run nothing
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag cheat --cheat           # with the cheating benchmark signals
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag placebo --placebo       # with pure-noise placebo signals
    python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag cheat_placebo --cheat --placebo

NOTES
    - --from re-uses the outputs of the earlier phases as they are on disk. If you changed an earlier phase
      (code or config), start from that phase, not later.
    - The phases of one run_id overwrite their own outputs. Use a new --tag to keep a previous result.
'''

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # `import config...` works wherever the script is started from

from config.paths import get_paths, run_id_from_args
from src.signals.cheat import check_benchmark_tag
from src.portfolio.weights_backtest import holdout_checks
from src.utils import console as out
from src.utils.console import num


# =============================================================================
# THE PHASES
# =============================================================================

PHASES = [
    ('04', '04_generate_signals.py',     'build the candidate signals and the labels'),
    ('05', '05_evaluate_signals.py',     'test the signals, keep the ones that are not luck'),
    ('05b', '05b_robustness.py',         'change one thing at a time: are the kept signals robust?'),
    ('06', '06_fit_combiner.py',         'combine the kept signals into one score'),
    ('07', '07_estimate_risk_model.py',  'estimate how the stocks move together'),
    ('08', '08_construct_weights.py',    'build the long-short books'),
    ('09', '09_run_backtest.py',         'backtest with trading costs'),
]
PHASE_IDS = [p[0] for p in PHASES]


def required_inputs(phase_id: str, cfg) -> list:
    '''
    Files that a phase reads. They must exist before the phase starts.
    Keep this list equal to what the phase script really opens.
    '''
    signals = cfg.stage_dir('signals')
    en_scores = cfg.stage_dir('en_scores') / 'en_scores.parquet'
    risk = cfg.stage_dir('risk_model')
    weights = cfg.stage_dir('weights')
    return {
        '04': [cfg.features_file, cfg.ohlcv_file],
        '05': [signals / 'signals.parquet', signals / 'config.json'],
        '05b': [signals / 'signals.parquet', cfg.stage_dir('signal_eval') / 'selected_signals.json', cfg.ohlcv_file],
        '06': [signals / 'signals.parquet', cfg.stage_dir('signal_eval') / 'selected_signals.json'],
        '07': [en_scores, cfg.features_file],
        '08': [en_scores, risk / 'cov.parquet', risk / 'clusters.parquet', risk / 'summary.json'],
        '09': [weights / 'weights.parquet', weights / 'weights_diag.parquet', cfg.ohlcv_file, cfg.features_file],
    }[phase_id]


def missing_inputs(phase_id: str, cfg) -> list:
    return [str(f) for f in required_inputs(phase_id, cfg) if not Path(f).exists()]


# =============================================================================
# RUNNING
# =============================================================================

def run_phase(phase_id: str, script: str, title: str, date: str, tag: str, cheat: bool = False,
              placebo: bool = False) -> bool:
    '''Check the inputs, run the script as a subprocess, return True if it succeeded.'''
    cfg = get_paths(run_id=run_id_from_args(date, tag))
    print(f'\n\n>>> stage {phase_id}: {title}\n')

    missing = missing_inputs(phase_id, cfg)
    if missing:
        out.fail('inputs missing. Run the earlier stages first:')
        for m in missing:
            out.info('  missing', out.short_path(m))
        return False

    cmd = [sys.executable, str(ROOT / 'scripts' / 'pipeline' / script), '--date', date, '--tag', tag]
    if cheat and phase_id == '04':
        cmd.append('--cheat')                       # only stage 04 builds the benchmark signals
    if placebo and phase_id == '04':
        cmd.append('--placebo')
    env = {**os.environ, 'PYTHONPATH': str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')}
    start = time.time()
    sys.stdout.flush()                              # our lines first, then the stage's own output
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    minutes = (time.time() - start) / 60

    if result.returncode != 0:
        out.fail(f'stage {phase_id} stopped with code {result.returncode} after {_duration(minutes)}')
        return False
    TIMES[phase_id] = minutes
    return True


TIMES = {}


def _duration(minutes: float) -> str:
    return f'{minutes * 60:.0f} s' if minutes < 1 else f'{minutes:.1f} min'


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def print_headline(cfg) -> None:
    '''
    The few numbers that matter, from the files of the stages, then ONE checklist: would you paper-trade this?
    Every check must pass. Each one blocks a different way to fool yourself.
    '''
    sel = _read_json(cfg.stage_dir('signal_eval') / 'selected_signals.json')
    report = _read_json(cfg.stage_dir('signal_eval') / 'signal_report.json') or {}
    model = _read_json(cfg.stage_dir('en_model') / 'model.json')
    metrics = _read_json(cfg.stage_dir('backtest') / 'metrics.json') or {}
    checks = []
    if sel is not None:
        kept = sel['signals']
        trials = (report.get('selection_config') or {}).get('n_trials_extra', 0)
        out.info('05 signals kept', f'{len(kept)} of {report.get("n_signals", "?")} (+ {trials} tried in earlier runs): '
                 f'{", ".join(kept) or "none"}')
        checks.append((len(kept) > 0, f'not luck in the search period: {len(kept)} signal(s) pass the 3 gates of 05'))
    robust = _read_json(cfg.stage_dir('signal_eval') / 'robustness.json')
    if robust:
        weak = [k for k, ok in robust.items() if not ok]
        checks.append((not weak, f'robust: {len(robust) - len(weak)} of {len(robust)} signals survive small changes'
                       + (f'. Fragile: {", ".join(weak)}' if weak else '')))
    if model:
        s, h = (model.get('search_report') or {}).get('ic_mean'), (model.get('holdout_report') or {}).get('ic_mean')
        out.info('06 prediction quality', f'IC {num(s, "+.3f")} development, {num(h, "+.3f")} holdout '
                 f'(IC: rank correlation of the score with the next {model.get("horizon", "?")}-day return; 0 = none)')
        if h is not None:
            checks.append((h > 0, f'predicts the holdout: IC {h:+.3f} (should be above 0)'))
    m = metrics.get('holdout')
    if m and m.get('sharpe') is not None:
        gross_ret, cost = m.get('gross_return_simple_ann'), m.get('cost_ann')
        out.info('09 holdout, before costs', f'{num(gross_ret, "+.1%")} a year, Sharpe {num(m.get("sharpe_gross"), "+.2f")}')
        out.info('09 holdout, after costs', f'{num(None if gross_ret is None else gross_ret - cost, "+.1%")} a year, '
                 f'Sharpe {m["sharpe"]:+.2f}, worst fall {m["max_drawdown"]:.1%}')
        checks += holdout_checks(m)
    elif metrics:
        out.warn('no holdout in the backtest: the only honest number is missing')
        checks.append((False, 'a holdout result exists'))
    if not checks:
        return

    print()
    print(out.INDENT + 'CHECKLIST: would you paper-trade this?')
    for ok, text in checks:
        out.verdict(ok, text)
    n_fail = sum(not ok for ok, _ in checks)
    print()
    out.verdict(n_fail == 0, 'ALL CHECKS PASS: a candidate for paper trading (live prices, no money) before real money'
                if n_fail == 0 else f'{n_fail} of {len(checks)} checks fail: do not trade this')


def main():
    parser = argparse.ArgumentParser(description='Run the pipeline phases 04 to 09')
    parser.add_argument('--date', type=str, required=True, help='Run date, YYYY-MM-DD (used in the run_id)')
    parser.add_argument('--tag', type=str, default='default', help='Run tag (default: default)')
    parser.add_argument('--from', dest='from_phase', type=str, default='04', choices=PHASE_IDS,
                        help='First phase to run (default: 04)')
    parser.add_argument('--only', dest='only_phase', type=str, choices=PHASE_IDS, help='Run this phase only')
    parser.add_argument('--cheat', action='store_true',
                        help='Add the cheating benchmark signals in 04 (the tag must contain "cheat")')
    parser.add_argument('--placebo', action='store_true',
                        help='Add placebo signals (pure noise) in 04 (the tag must contain "placebo")')
    parser.add_argument('--brief', action='store_true',
                        help='Compact output: numbers and verdicts only, no "why" and no notes')
    parser.add_argument('--check', action='store_true', help='Check the inputs of the phases and run nothing')
    args = parser.parse_args()

    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', args.date):
        parser.error(f'--date must be YYYY-MM-DD, got {args.date!r}')
    try:
        check_benchmark_tag(args.tag, args.cheat, args.placebo)
    except ValueError as e:
        parser.error(str(e))
    if args.only_phase and args.from_phase != '04':
        parser.error('use --only or --from, not both')

    if args.brief:
        os.environ['QAL_BRIEF'] = '1'               # read by src/utils/console.py in every stage
        out.BRIEF = True
    run_id = run_id_from_args(args.date, args.tag)
    cfg = get_paths(run_id=run_id)
    phases = [args.only_phase] if args.only_phase else PHASE_IDS[PHASE_IDS.index(args.from_phase):]

    out.stage('04-09', 'Run one experiment', 'From candidate signals to a backtest after costs, one stage at a time.')
    out.info('run', run_id)
    for pid in phases:
        out.info(f'  stage {pid}', next(p[2] for p in PHASES if p[0] == pid))
    out.note('each stage stops the chain if a check fails. Read the [FAIL] and [WARN] lines.')

    # --check: report the inputs of every phase. A phase whose inputs are made by an earlier phase of
    # this same call is reported as "missing", because nothing has run yet.
    if args.check:
        out.step(1, 1, 'Input check (nothing is run)')
        for pid in phases:
            missing = missing_inputs(pid, cfg)
            out.verdict(not missing, f'stage {pid}: inputs ' + ('present' if not missing else 'MISSING'))
            for m in missing:
                out.info('  missing', out.short_path(m))
        return

    start = time.time()
    for pid in phases:
        _, script, title = next(p for p in PHASES if p[0] == pid)
        if not run_phase(pid, script, title, args.date, args.tag, args.cheat, args.placebo):
            out.fail(f'PIPELINE STOPPED at stage {pid}.')
            sys.exit(1)

    print('\n')
    out.stage('04-09', 'Result of the experiment', 'The few numbers that decide. The holdout is the honest test.')
    out.info('run', f'{run_id}, done in {_duration((time.time() - start) / 60)} '
             f'({", ".join(f"{k} {_duration(v)}" for k, v in TIMES.items())})')
    print_headline(cfg)


if __name__ == '__main__':
    main()
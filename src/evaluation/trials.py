'''
=========================================================
Trial registry: the runs folder remembers what you tried
=========================================================

THE PROBLEM
    Stage 05 corrects for the signals tested in ONE run. Stage 09 judges ONE look at the holdout.
    But a researcher runs many experiments on the same data and keeps the one that looks best.
    Each extra try is a new chance to be lucky. A person forgets to count them. A folder does not.

THE SOLUTION: count from the folder
    Every experiment leaves runs/{date}_{tag}/. So the runs folder is the record of the search:

        runs/
          2026-11-20_idea1/signals/config.json     signals tried: mom5, vol20, ...
          2026-11-20_idea1/en_model/model.json     the holdout was looked at (06 prints its IC, 09 its Sharpe)
          2026-11-24_idea2/signals/config.json     signals tried: mom5, mom252 rank, ...
          2026-11-27_idea3/                        <- this run

        earlier trials  = distinct signals (feature, method, params) of the earlier runs that are NOT in this run
                          -> stage 05: p_all = p_RW x (K + earlier trials) / K
        holdout looks   = earlier runs that reached stage 06, plus this run
                          -> stage 09: the Sharpe range is widened (Bonferroni over the looks)

RULES
    - "Earlier" = another run_id with a date <= the date of this run. So the result of a run does not change
      when you add runs LATER (the golden reference stays stable).
    - Benchmark runs (--cheat, --placebo) are not holdout looks: their answer is known in advance.
      Their normal signals still count as trials (the same signal is counted once).
    - Deleting a run folder deletes its trials. Do not do it to make a test pass.

shortcut: the same run_id re-run with other knobs (--from 07) is one look, not several. Use a new tag per idea.
'''

import json
from pathlib import Path

from scipy.stats import norm


def _signals_config(run: Path) -> dict:
    f = run / 'signals' / 'config.json'
    return json.loads(f.read_text()) if f.exists() else {}


def earlier_runs(runs_dir: Path, run_id: str) -> list:
    '''The other run folders with a date (first 10 characters of the name) <= the date of run_id.'''
    if not Path(runs_dir).exists():
        return []
    return sorted(p for p in Path(runs_dir).iterdir()
                  if p.is_dir() and p.name != run_id and p.name[:10] <= run_id[:10])


def signal_ids(cfg: dict) -> set:
    '''The signals a run really tested: its specs minus the skipped ones, as JSON text (params included).'''
    skipped = {json.dumps(s['spec'], sort_keys=True) for s in cfg.get('skipped_specs') or []}
    return {json.dumps(list(s), sort_keys=True) for s in cfg.get('signal_specs') or []} - skipped


def earlier_trials(runs_dir: Path, run_id: str) -> "tuple[int, int]":
    '''(signals tested in earlier runs and not in this one, number of earlier runs).'''
    runs = earlier_runs(runs_dir, run_id)
    before = set().union(*(signal_ids(_signals_config(r)) for r in runs))
    now = signal_ids(_signals_config(Path(runs_dir) / run_id))
    return len(before - now), len(runs)


def holdout_looks(runs_dir: Path, run_id: str) -> int:
    '''1 (this run) + the earlier non-benchmark runs that reached stage 06 (which reports the holdout IC).'''
    def looked(r: Path) -> bool:
        cfg = _signals_config(r)
        return (r / 'en_model' / 'model.json').exists() and not (cfg.get('cheat') or cfg.get('placebo'))
    return 1 + sum(looked(r) for r in earlier_runs(runs_dir, run_id))


def widened_z(looks: int, level: float = 0.95) -> float:
    '''
    z of a two-sided range that holds for ALL `looks` at once (Bonferroni): each look gets (1 - level) / looks.
        1 look: 1.96    3 looks: 2.39    10 looks: 2.81    30 looks: 3.14
    '''
    return float(norm.ppf(1.0 - (1.0 - level) / (2.0 * max(1, int(looks)))))

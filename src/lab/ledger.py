'''
The ledger: one line per thing you tried on a dataset, in data/clean/.../lab/ledger.jsonl. It is append-only.

WHY
    The best of 50 ideas looks good by luck. The p-value and the deflated Sharpe can correct for that only if they
    know the 50. A person forgets. So the app writes a line for EVERY evaluation, every value of a GRID, every blend,
    and every look at the holdout.

        {"when": ..., "what": "strategy" | "variant" | "blend" | "book" | "holdout", "id": ..., ...}

    trials          distinct ids of strategies, variants, blends and books  +  distinct signals of the pipeline runs
    holdout looks   distinct holdout openings  +  pipeline runs that reached stage 06
    Running the same code with the same settings twice is ONE trial. Changing a setting makes a new one.

Deleting the file deletes the memory of what you tried. The p-values are then wrong, in your favour.
'''
import json
from datetime import datetime
from pathlib import Path

from src.evaluation.trials import earlier_trials, holdout_looks

ALL_RUNS = '9999-12-31_all'                          # a run id after every real one: "count all the runs"


def read(lab: Path) -> list:
    f = Path(lab) / 'ledger.jsonl'
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def write(lab: Path, what: str, ids: list, **info) -> int:
    '''Add the ids that are not in the ledger yet. Returns how many were new.'''
    known = {(r['what'], r['id']) for r in read(lab)}
    new = [i for i in dict.fromkeys(ids) if (what, i) not in known]
    if new:
        Path(lab).mkdir(parents=True, exist_ok=True)
        with open(Path(lab) / 'ledger.jsonl', 'a') as f:
            for i in new:
                f.write(json.dumps({'when': datetime.now().isoformat(timespec='seconds'), 'what': what, 'id': i, **info}) + '\n')
    return len(new)


def pipeline_trials(runs: Path) -> int:
    return earlier_trials(runs, ALL_RUNS)[0]


def count(lab: Path, runs: Path) -> dict:
    '''{'lab', 'pipeline', 'trials', 'looks'}: what the statistics must correct for, now.'''
    rows = read(lab)
    in_lab = len({(r['what'], r['id']) for r in rows if r['what'] != 'holdout'})
    looks = len({r['id'] for r in rows if r['what'] == 'holdout'})
    pipe = pipeline_trials(runs)
    return {'lab': in_lab, 'pipeline': pipe, 'trials': in_lab + pipe, 'looks': looks + holdout_looks(runs, ALL_RUNS) - 1}

'''
Tests for the trial registry (src/evaluation/trials.py), on a hand-made runs folder.

  1. earlier trials = distinct signals of earlier runs that are not in this run (skipped specs do not count)
  2. later runs do not count (the result of a run does not change when you add runs after it)
  3. holdout looks = this run + earlier non-benchmark runs that reached stage 06
  4. the widened z grows with the number of looks, 1.96 for one look
'''

import json

import pytest

from src.evaluation.trials import earlier_trials, holdout_looks, widened_z


def _run(runs, run_id, specs, skipped=(), looked=False, cheat=False):
    d = runs / run_id
    (d / 'signals').mkdir(parents=True)
    (d / 'signals' / 'config.json').write_text(json.dumps({
        'signal_specs': specs, 'skipped_specs': [{'spec': s, 'reason': 'x'} for s in skipped], 'cheat': cheat}))
    if looked:
        (d / 'en_model').mkdir()
        (d / 'en_model' / 'model.json').write_text('{}')


def test_registry_counts_earlier_runs_only(tmp_path):
    a, b, c = ['mom5', 'rank', {}], ['vol20', 'rank', {}], ['mom5', 'zscore_clip', {'low': -3, 'high': 3}]
    _run(tmp_path, '2026-01-01_a', [a, b], looked=True)
    _run(tmp_path, '2026-01-02_cheat', [a, c], skipped=[c], looked=True, cheat=True)
    _run(tmp_path, '2026-01-03_now', [a])
    _run(tmp_path, '2026-02-01_later', [['x', 'rank', {}]], looked=True)
    assert earlier_trials(tmp_path, '2026-01-03_now') == (1, 2)      # b only: a is in this run, c was skipped
    assert holdout_looks(tmp_path, '2026-01-03_now') == 2           # this run + a (the cheat run is a benchmark)
    assert earlier_trials(tmp_path, '2026-01-01_a') == (0, 0)


def test_widened_z():
    assert widened_z(1) == pytest.approx(1.96, abs=0.01)
    assert widened_z(10) == pytest.approx(2.81, abs=0.01)
    assert widened_z(10) > widened_z(3) > widened_z(1)

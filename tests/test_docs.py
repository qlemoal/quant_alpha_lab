'''The showcase (README.md, docs/index.html): the links work, the numbers are the saved ones, and git has the right names.'''
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = 'https://github.com/qlemoal/quant_alpha_lab/blob/main/'
README = (ROOT / 'README.md').read_text()
PAGE = (ROOT / 'docs' / 'index.html').read_text()
US = ROOT / 'data' / 'clean' / 'equities' / 'US'


def exact(path: str) -> bool:
    '''True if the path exists with exactly these capital letters (macOS does not care, Linux does).'''
    here = ROOT
    for part in Path(path).parts:
        if not here.is_dir() or part not in os.listdir(here):
            return False
        here = here / part
    return True


def test_links_point_to_files():
    links = re.findall(r'(?:\]\(|src="|srcset=")((?!https?:|mailto:|#)[^)"]+)', README) + re.findall(re.escape(REPO) + r'([^"]+)', PAGE)
    assert len(links) > 60
    assert [x for x in links if not exact(x)] == []


def test_anchors_exist():
    titles = {re.sub(r'[^\w\- ]', '', t.lower()).strip().replace(' ', '-') for t in re.findall(r'^#+ (.+)$', README, re.M)}
    assert [a for a in re.findall(r'\]\(#([^)]+)\)', README) if a not in titles] == []
    ids = set(re.findall(r'id="([^"]+)"', PAGE))
    assert [a for a in re.findall(r'href="#([^"]+)"', PAGE) if a not in ids] == []


def test_readme_numbers_are_the_saved_ones():
    lab = US / 'SYNTH_NL' / 'daily' / 'lab'
    add = json.loads(next(lab.glob('added_value/book-core__eval-reversal*.json')).read_text())['reports']
    book, mix = (add[k]['metrics']['sharpe'] for k in ('book', 'mix'))
    assert f'**{book:.2f} to {mix:.2f}**' in README
    v = json.loads(next(lab.glob('evaluations/gbm_all*/result.json')).read_text())['model']['versus_linear']
    assert f'rank IC {v["ic"]:.3f} for the trees, {v["ic_linear"]:.3f} for the straight line, p = {v["p"]:.2f}' in README
    m = json.loads((US / 'SYNTH/daily/runs/2026-01-01_reference/backtest/metrics.json').read_text())['holdout']
    assert f'Sharpe {m["sharpe"]:.2f} after costs [{m["sharpe_ci95"][0]:.2f}, {m["sharpe_ci95"][1]:.2f}], beta {m["market_beta"]:.2f}' in README
    assert f'Sharpe {m["sharpe_vs_cost_multiplier"]["2x"]:.2f} |' in README


def test_git_has_the_same_capital_letters_as_the_disk():
    '''Git kept src/.../IC while the code imports ic: it worked on this Mac and on no other computer.'''
    r = subprocess.run(['git', 'ls-files', 'src', 'app', 'config'], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        pytest.skip('not a git repository')
    assert [f for f in r.stdout.splitlines() if (ROOT / f).exists() and not exact(f)] == []

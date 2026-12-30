'''
BUILD THE SHOWCASE: the diagrams of README.md (docs/images/, light and dark) and the walkthrough docs/index.html.

    saved results (lab/*.json, metrics.json) ──> docs_figures.py ──> docs/images/*.svg
                                             └─> docs_steps.py   ──> docs/index.html

    python scripts/demos/build_docs.py

Every measured number of the page is read from a saved result, so a picture cannot disagree with the lab.
'''
import json
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import docs_figures as figures  # noqa: E402

US = ROOT / 'data' / 'clean' / 'equities' / 'US'
LAB = US / 'SYNTH_NL' / 'daily' / 'lab'


def results() -> dict:
    from src.lab import book, evaluate
    one = lambda pattern: json.loads(next(iter(sorted(LAB.glob(pattern)))).read_text())
    runs = US / 'SYNTH' / 'daily' / 'runs'
    R = {'evals': [json.loads(f.read_text()) for f in sorted(LAB.glob('evaluations/*/result.json'))],
         'reversal': one('evaluations/reversal_in*/result.json'), 'gbm': one('evaluations/gbm_all*/result.json'),
         'core': one('books/core/book.json'), 'twice': one('books/same_bet_twice/book.json'),
         'add_reversal': one('added_value/book-core__eval-reversal_in*.json'), 'add_gbm': one('added_value/book-core__eval-gbm*.json'),
         'reference': json.loads((runs / '2026-01-01_reference' / 'backtest' / 'metrics.json').read_text()),
         'golden': json.loads((ROOT / 'tests' / 'golden' / 'synthetic_reference.json').read_text()),
         'gates': json.loads((runs / '2026-11-26_dev3_cheat_placebo' / 'signal_eval' / 'signal_report.json').read_text())['gates'],
         'p_all': lambda r: evaluate.adjusted_p(r['predictive']['p_rw'], r['predictive']['k'], r['trials']),
         'verdict': evaluate.verdict, 'verdict_add': book.verdict}
    return R


def palettes() -> dict:
    '''The colours of the app (app/ui.py), read without starting Streamlit.'''
    src = re.search(r"^C = (\{.*?\n.*?\)\})", (ROOT / 'app' / 'ui.py').read_text(), re.S | re.M).group(1)
    return eval(src, {'dict': dict})          # our own file, one literal


def main() -> None:
    from docs_steps import page
    R, C = results(), palettes()
    out = ROOT / 'docs' / 'images'
    for name, draw in figures.README.items():
        for mode, c in C.items():
            (out / f'{name}-{mode}.svg').write_text(draw(c, R).svg(frame=True))
    (ROOT / 'docs' / 'index.html').write_text(page(R, C))
    print(f'{2 * len(figures.README)} images in docs/images, and docs/index.html')


if __name__ == '__main__':
    main()

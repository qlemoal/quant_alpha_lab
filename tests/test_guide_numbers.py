'''The worked examples of app/guide.html are recomputed, so the guide cannot teach a wrong number.'''
import numpy as np
from scipy.stats import norm, spearmanr

from config.paths import ROOT
from src.evaluation.signals.dsr import deflated_sharpe, expected_max_sharpe
from src.evaluation.trials import widened_z
from src.lab.evaluate import adjusted_p
from src.risk.weights_pipeline import project_out

GUIDE = (ROOT / 'app' / 'guide.html').read_text()


def test_luck_section():
    assert np.isclose(spearmanr([1, 2, 3, 4, 5], [2, 1, 3, 5, 4]).statistic, 0.8) and '= 0.80' in GUIDE
    assert np.isclose(adjusted_p(0.012, 6, 30), 0.06) and '= 0.06 ' in GUIDE
    best = [expected_max_sharpe(n, 1 / 1511) * 252 ** 0.5 for n in (10, 30, 100)]
    assert [f'{b:.2f}' for b in best] == ['0.64', '0.85', '1.03'] and '0.64      0.85      1.03' in GUIDE
    dsr = [deflated_sharpe(s / 252 ** 0.5, 1512, 0, 3, n, 1 / 1511) for s, n in ((1.0, 1), (1.0, 30), (1.5, 30))]
    assert [f'{x:.0%}' for x in dsr] == ['99%', '65%', '94%']
    assert [f'{widened_z(k):.2f}' for k in (1, 3, 10)] == ['1.96', '2.39', '2.81']


def test_book_section():
    s, beta = np.array([1.0, 0.2, -0.4, -0.8]), np.array([1.4, 1.0, 0.8, 0.8])
    w = s / np.abs(s).sum()
    assert [f'{x:+.2f}' for x in w] == ['+0.42', '+0.08', '-0.17', '-0.33'] and f'{beta @ w:+.2f}' == '+0.27'
    new = project_out(w, np.vstack([np.ones(4), beta]))
    assert [f'{x:+.2f}' for x in new] == ['-0.03', '+0.08', '+0.06', '-0.11'] and np.allclose([new.sum(), beta @ new], 0)


def test_first_strategy_and_mix():
    x = np.array([8, -2, 1, -7.0])
    z = -(x - x.mean()) / x.std(ddof=1)
    assert np.allclose(z, [-1.28, 0.32, -0.16, 1.12], atol=0.005) and np.allclose(np.tanh(z), [-0.86, 0.31, -0.16, 0.81], atol=0.005)
    mix = [0.9 / np.sqrt(0.75 ** 2 + 0.25 ** 2 + 2 * 0.75 * 0.25 * r) for r in (0.2, 0.7)]
    assert [f'{m:.2f}' for m in mix] == ['1.08', '0.96']
    assert round(1 / norm.cdf(-1)) == 6                    # "a true Sharpe of 1 is below zero in about 1 year of 6"

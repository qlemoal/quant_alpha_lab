'''
The lab of the app (src/lab) on a tiny fake market where the truth is known: one strong planted effect
(5-day reversal), and nothing else. The engine must find it, reject noise, catch the future, and count honestly.
'''
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from src.data.synthetic import SyntheticConfig, simulate_market, ticker_frame
from src.features.feature_pipeline import build_features
from src.lab import book, check, evaluate, ledger, ml
from src.lab import dataset as dataset_module
from src.lab.dataset import Dataset
from src.lab.panel import Panel
from src.lab.templates import FEATURE, STRATEGIES
from src.signals.strategy import load_strategy

WINDOWS = {'beta': [60, 252], 'momentum': [5, 20], 'momentum_skip': [(252, 21)], 'volatility': [20, 60, 252], 'adv': [60]}
HEAD = "FAMILY, SIGN, INTUITION, REFERENCE = 'reversal', {sign}, 'planted', 'test'\n"
GOOD = HEAD.format(sign=-1) + "def signal(d):\n    return d['logret'].ts_sum(5)\n"
NOISE = HEAD.format(sign=1) + '''import numpy as np
def signal(d):
    import zlib                                   # a fixed random number per stock and week: no information, no future
    k = d.keys.select('ticker', 'date').rows()
    return np.array([zlib.crc32(f'{t}{x.isocalendar()[:2]}'.encode()) % 9973 for t, x in k], dtype=float)
'''


@pytest.fixture(scope='module')
def ds(tmp_path_factory):
    '''60 stocks, 5.5 years, holdout of 250 days.'''
    mp = pytest.MonkeyPatch()
    mp.delenv('QAL_LAB_DIR', raising=False)
    base = tmp_path_factory.mktemp('mini')
    cfg = SyntheticConfig(n_tickers=60, n_days=1400, seed=11, c_rev=0.0025, c_vol=0.0, c_liq=0.0, c_mom=0.0)
    mkt = simulate_market(cfg)
    rows = []
    for j in range(cfg.n_tickers):
        f = ticker_frame(mkt, j)
        f = f.reset_index() if 'Date' not in f.columns else f
        k = f['Adj Close'] / f['Close']
        rows.append(pd.DataFrame({'date': pd.to_datetime(f['Date']).dt.date, 'ticker': f'S{j:03d}', 'open': f['Open'], 'high': f['High'], 'low': f['Low'],
                                  'close': f['Adj Close'], 'close_raw': f['Close'], 'volume': f['Volume'].astype(float), 'open_adj': f['Open'] * k}))
    px = pl.from_pandas(pd.concat(rows)).with_columns(pl.col('date').cast(pl.Date))
    (base / 'ohlcv').mkdir()
    (base / 'features').mkdir()
    px.write_parquet(base / 'ohlcv' / 'ohlcv.parquet')
    build_features(px.lazy(), WINDOWS, 20).collect().write_parquet(base / 'features' / 'features.parquet')
    d = Dataset('MINI', base, holdout_dates=250)
    yield d
    mp.undo()


def write(folder, name, code):
    f = folder / f'{name}.py'
    f.write_text(code)
    return f


# ------------------------------------------------------------------ the panel
def tiny():
    days = pd.bdate_range('2024-01-01', periods=4).date
    return Panel(pl.DataFrame({'ticker': ['A'] * 4 + ['B'] * 4, 'date': list(days) * 2, 'x': [1.0, 2, 4, 8, 3, 3, 3, 0],
                               'fwdret5': [9.0] * 8}).with_columns(pl.col('date').cast(pl.Date)).lazy())


def test_panel_by_hand():
    d = tiny()
    assert d['x'].ts_lag(1).s.to_list() == [None, 1, 2, 4, None, 3, 3, 3]          # never crosses two stocks
    assert d['x'].ts_mean(2).s.to_list() == [None, 1.5, 3, 6, None, 3, 3, 1.5]
    assert d['x'].cs_rank().s.to_list() == [-1, -1, 1, 1, 1, 1, -1, -1]
    assert np.allclose((d['x'] - d['x'].cs_mean()).s.to_list(), [-1, -0.5, 0.5, 4, 1, 0.5, -0.5, -4])
    assert (d['x'] > 2).then(d['x'], 0).s.to_list() == [0, 0, 4, 8, 3, 3, 3, 0]
    assert d.from_wide(d['x'].wide()).s.to_list() == d['x'].s.to_list()
    assert np.allclose(d['x'].cs_zscore().ts_lag(1).s.drop_nulls(), d['x'].ts_lag(1).cs_zscore().s.drop_nulls())   # any nesting


def test_panel_refuses_the_future():
    d = tiny()
    with pytest.raises(KeyError, match='FUTURE'):
        d['fwdret5']
    with pytest.raises(ValueError, match='negative lag'):
        d['x'].ts_lag(-1)
    with pytest.raises(TypeError, match='then'):
        bool(d['x'] > 1)


# ------------------------------------------------------------------ the test button
def test_check_finds_the_bugs(ds, tmp_path):
    assert check.run(ds, write(tmp_path, 'good', GOOD))['ok']
    cases = {
        'future': ("def signal(d):\n    r = d['logret'].wide()\n    return r.shift(-1)\n", 'uses the future'),
        'whole_mean': ("def signal(d):\n    r = d['logret'].wide()\n    return r - r.mean()\n", 'uses the future'),
        'typo': ("def signal(d):\n    return d['logrt']\n", 'Did you mean'),
        'no_return': ("def signal(d):\n    d['logret']\n", 'return statement'),
        'syntax': ("def signal(d)\n    return 1\n", 'SyntaxError'),
        'constant': ("def signal(d):\n    return d['logret'] * 0\n", 'same value'),
    }
    for name, (code, text) in cases.items():
        r = check.run(ds, write(tmp_path, name, HEAD.format(sign=1) + code))
        bad = [c for c in r['checks'] if c['status'] == 'fail']
        assert not r['ok'] and text in bad[0]['text'], (name, r['checks'])
        if name == 'typo':
            assert bad[0]['line'] == 3                       # the line of the user, not of the library
    assert ledger.read(ds.lab) == []                         # a test is never a trial


def test_templates_work(ds, tmp_path):
    for i, code in enumerate(STRATEGIES.values()):
        r = check.run(ds, write(tmp_path, f't{i}', code))
        assert r['ok'], r['checks']
    r = check.run_feature(ds, write(tmp_path, 'day_range', FEATURE))
    assert r['ok'], r['checks']


# ------------------------------------------------------------------ evaluate
@pytest.fixture(scope='module')
def good(ds, tmp_path_factory):
    path = write(tmp_path_factory.mktemp('s'), 'planted', GOOD.replace("def signal(d):\n    return d['logret'].ts_sum(5)",
                 "GRID = {'w': [3, 5, 8, 10]}\ndef signal(d, w=5):\n    return d['logret'].ts_sum(w)"))
    eid = evaluate.evaluate(ds, path, log=lambda *a: None)
    return eid, evaluate.read_json(ds.lab / 'evaluations' / eid / 'result.json')


def test_the_planted_effect_is_found_and_noise_is_not(ds, good, tmp_path):
    _, res = good
    assert res['predictive']['mean_ic'] > 0.03 and evaluate.verdict(res)[1][0] == 'pass'
    assert len(res['predictive']['variants']) == 4 and 0 <= res['predictive']['pbo']['pbo'] <= 1
    eid = evaluate.evaluate(ds, write(tmp_path, 'noise', NOISE), log=lambda *a: None)
    bad = evaluate.read_json(ds.lab / 'evaluations' / eid / 'result.json')
    assert abs(bad['predictive']['mean_ic']) < 0.02 and evaluate.verdict(bad)[1][0] == 'fail'


def test_nothing_after_the_search_period_is_shown(ds, good):
    eid, res = good
    f = ds.lab / 'evaluations' / eid
    assert pl.read_parquet(f / 'returns.parquet')['date'].max() < ds.periods['holdout_start']
    assert pl.read_parquet(f / 'ic.parquet')['date'].max() <= ds.periods['train_end']
    assert max(y['year'] for y in res['pnl']['years']) <= ds.periods['holdout_start'].year


def test_the_trial_is_written_before_the_result(ds, tmp_path, monkeypatch):
    before = ledger.count(ds.lab, ds.runs)['trials']
    monkeypatch.setattr(evaluate, 'predictive', lambda *a: (_ for _ in ()).throw(RuntimeError('crash')))
    path = write(tmp_path, 'crash', GOOD.replace('ts_sum(5)', 'ts_sum(7)'))
    for _ in range(2):                                       # the same code twice = one trial
        with pytest.raises(RuntimeError):
            evaluate.evaluate(ds, path, log=lambda *a: None)
    assert ledger.count(ds.lab, ds.runs)['trials'] == before + 1


def test_old_results_get_weaker_with_new_trials(good):
    _, res = good
    p = res['predictive']
    assert evaluate.adjusted_p(p['p_rw'], p['k'], 400) == min(1.0, p['p_rw'] * 100)
    assert evaluate.deflated(res['pnl']['dsr'], 1000) < evaluate.deflated(res['pnl']['dsr'], 1)


def test_holdout_is_counted(ds, good):
    eid, res = good
    f = ds.lab / 'evaluations' / eid
    looks = ledger.count(ds.lab, ds.runs)['looks']
    h = evaluate.open_holdout(ds, eid, pl.read_parquet(f / 'weights.parquet'), res['settings'], pl.read_parquet(f / 'scores.parquet'))
    assert ledger.count(ds.lab, ds.runs)['looks'] == looks + 1 and h['looks'] == looks + 1
    assert min(h['returns']['date']) >= str(ds.periods['holdout_start'])


# ------------------------------------------------------------------ the risk model and the book
def test_risk_cache_equals_stage_07(ds):
    from src.risk.risk_model import estimate_risk_model_for_date
    from src.risk.risk_pipeline import make_returns_panel, plan_matrix, plan_rebalances
    cfg = dataset_module.stage_config('07_estimate_risk_model', 'RISK_CONFIG')
    day = ds.risk.dates[-3]
    panel = make_returns_panel(ds.lf.select('date', 'ticker', 'logret').collect())
    plan = plan_rebalances(panel, [pd.Timestamp(day).date()], cfg['lookback_window'], cfg['min_obs'], cfg['min_assets'])[0][0]
    names, M = plan_matrix(panel, plan)
    full = estimate_risk_model_for_date(M, names, day, cfg)['cov']
    cov, tickers, _ = ds.risk.get(day)
    assert tickers == names and np.allclose(cov, full, atol=1e-6)
    w = np.random.default_rng(0).normal(size=len(names))
    assert np.isclose(ds.risk.book_vol(day, dict(zip(names, w))), np.sqrt(w @ full @ w), rtol=1e-5)


def test_added_value_knows_a_copy_from_a_new_idea(ds, good, tmp_path):
    eid, _ = good
    copy = evaluate.evaluate(ds, write(tmp_path, 'copycat', GOOD.replace('ts_sum(5)', 'ts_sum(6)')), log=lambda *a: None)
    r = book.add_value(ds, f'eval:{eid}', f'eval:{copy}', log=lambda *a: None)
    assert r['corr']['daily'] > 0.8                                       # nearly the same bet
    alone, mix0 = r['reports']['book']['metrics'], r['curve'][0]
    assert np.isclose(alone['sharpe'], mix0['sharpe'], atol=1e-6)         # 0% of the candidate is the book
    assert max(r['returns']['date']) < str(ds.periods['holdout_start'])
    with pytest.raises(ValueError, match='already in'):
        book.add_value(ds, f'eval:{eid}', f'eval:{eid}', log=lambda *a: None)

    book.save_book(ds, 'pair', {f'eval:{eid}': 3, f'eval:{copy}': 1})
    book.save_book(ds, 'pair', {'book:pair': 0.5, f'eval:{copy}': 0.5})   # a book of a book is flat
    b = book.books(ds)[0]
    assert b['members'] == {f'eval:{eid}': 0.375, f'eval:{copy}': 0.625} and len(b['history']) == 2
    with pytest.raises(ValueError, match='letters'):
        book.save_book(ds, '../evil', {f'eval:{eid}': 1})


def test_a_member_of_a_book_is_what_its_own_report_says(ds, tmp_path):
    '''Same volatility target and same gross cap: at 40% volatility the cap binds, so a member without it shows another Sharpe.'''
    st = {'target_vol': 0.4, 'aum': 1e9}
    ids = [evaluate.evaluate(ds, write(tmp_path, f'm{w}', GOOD.replace('ts_sum(5)', f'ts_sum({w})')), st, log=lambda *a: None) for w in (4, 9)]
    book.save_book(ds, 'loud', {f'eval:{i}': 1 for i in ids}, settings=st)
    before = ledger.count(ds.lab, ds.runs)['trials']
    book.save_book(ds, 'loud', {f'eval:{i}': 1 for i in ids}, settings=st)                    # the same mix again: no new trial
    assert ledger.count(ds.lab, ds.runs)['trials'] == before
    B = next(b for b in book.books(ds) if b['name'] == 'loud')
    m = B['report']['members']
    r = m['corr'][0][1]
    assert np.isclose(m['bets'], 2 / (1 + r)) and np.allclose(m['risk'], [0.5, 0.5])            # two equal members, by hand
    assert [v[1] for v in book.verdict_book(B, 10)][3] == 'The members are different bets'
    own = [evaluate.read_json(ds.lab / 'evaluations' / i / 'result.json')['pnl']['metrics']['sharpe'] for i in ids]
    assert np.allclose(m['sharpe'], own, atol=0.02)


# ------------------------------------------------------------------ machine learning
def test_model_learns_the_planted_effect_and_never_sees_the_year(ds, tmp_path, monkeypatch):
    seen = []

    class Spy(LinearRegression):
        def fit(self, X, y):
            seen.append(len(X))
            return super().fit(X, y)
    m = load_strategy(write(tmp_path, 'lin', """KIND = 'model'
FAMILY, INTUITION, REFERENCE = 'ml', 'x', 'y'
FEATURES = ['mom5', 'vol60']
def model():
    from sklearn.linear_model import LinearRegression
    return LinearRegression()
"""))
    monkeypatch.setattr(ml, 'MIN_YEARS', 2.0)
    m.model = Spy
    pred, rep = ml.walk_forward(ds, m, ds.panel(), log=lambda *a: None)
    assert rep['importance'][0]['feature'] == 'mom5' and rep['importance'][0]['ic_lost'] > 0.02
    assert rep['shape']['y']['mom5'][0] > rep['shape']['y']['mom5'][-1]                        # losers rebound
    assert np.allclose(pred['x'].drop_nulls(), pred['linear'].drop_nulls())                    # the benchmark is the same model
    days = ds.labels['date'].unique().sort().to_list()
    for y in rep['years']:
        gap = sum(1 for d in days if pd.Timestamp(y['train_end']).date() < d and d.year < y['year'])
        assert gap >= 36
        assert y.get('locked') or 'ic' in y
    assert seen == sorted(seen)                                                                # the past only grows


def test_custom_feature_is_available_and_a_broken_one_is_left_out(ds, tmp_path):
    from src.lab.features import custom_features
    write(tmp_path, 'day_range', FEATURE)
    write(tmp_path, 'broken', 'def feature(d)\n')
    makers, mods, errors = custom_features(tmp_path)
    assert set(makers) == {'day_range20', 'day_range60'} and 'broken' in errors
    p = Panel(ds.lf, makers)
    hand = ((p['high'] - p['low']) / p['close_raw']).ts_mean(20)
    assert np.allclose(p['day_range20'].s.drop_nulls(), hand.s.drop_nulls())

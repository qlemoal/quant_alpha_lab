'''Design: write ONE strategy, test it until there is no bug, evaluate it alone. Four numbered zones, left to right.'''
import json

import catalog
import editor
import pandas as pd
import streamlit as st
import ui
from ui import P, fmt

from config.paths import ROOT
from src.lab import evaluate
from src.lab.templates import STRATEGIES

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']
FOLDER = ROOT / 'strategies'
TEST, EVAL = f'test_{ds.name}', f'eval_{ds.name}'

ui.track('strategy', (1, 2, 3))
name = editor.bar(FOLDER, STRATEGIES, 'strategy')
if not name:
    st.info('No strategy yet. Press **New** and start from a template.')
    st.stop()

data_col, code_col, side = st.columns([1.2, 2.3, 1.5], gap='medium')
job, ans = ui.JOBS.get(TEST), ui.job_answer(TEST)
mine = job and job['args'][1] == name                                 # the last test is about the open file
bad = next((c for c in (ans or {}).get('checks', []) if c['status'] == 'fail'), None) if mine else None
with data_col:
    st.markdown('### What you can use')
    ui.caption(f'The data of <b>{ds.name}</b>, one number per stock and day.')
    catalog.browser(ds, pages)
with code_col:
    st.markdown('### 1 · Write')
    ui.caption('FAMILY, SIGN, INTUITION: your reason, before any number. <b>signal(d)</b>: the idea. High = buy when SIGN is +1.')
    state = editor.edit(FOLDER, name, bad and bad['line'], bad['text'] if bad else '', height=600)
    editor.status(state)

with side:
    busy = ui.job_running(TEST) or ui.job_running(EVAL)
    st.markdown('### 2 · Test')
    ui.caption('Is there a bug? Does it see the future? <b>No performance is shown, no trial is counted.</b>')
    a, b = st.columns(2)
    if a.button('Save', width='stretch', disabled=state['saved'], help='Test and Evaluate save too'):
        editor.save(FOLDER, name)
        st.rerun()
    if b.button('Test', type='secondary', width='stretch', disabled=busy or state['conflict'], help='Looks for bugs. As often as you like.'):
        editor.save(FOLDER, name)
        ui.JOBS.pop(EVAL, None)                                       # an old answer next to a new one confuses
        ui.job_start(TEST, ['test', name], ds.name)
        st.rerun()
    if mine and 'code' not in job:
        job['code'] = state['code']                                   # what was tested: an edit after it needs a new test
    test_box = st.container()
    st.markdown('### 3 · Evaluate')
    ui.caption('Does it predict? Does it earn after costs? Is it luck? <b>Counts as 1 trial</b>, plus 1 for each other value of GRID.')
    go = st.button('Evaluate', type='primary', width='stretch', disabled=busy or state['conflict'], help='Runs the test again, then all the statistics.')
    with st.expander('What happens when I press Evaluate?'):
        st.code('''your signal    one number per stock and day
   |  score       compare the stocks of the day
   |  IC          rank correlation with the next 20 days
   v  luck        bootstrap, corrected for all trials
positions     buy high scores, sell low scores
   |  remove      market, clusters, other styles
   |  size        10% volatility a year
   v  trade       next open, 25% of the way each week
P&L           minus spread, impact, borrow
   |
   v
report        the last 3 years stay locked''', language=None)
    with st.expander('Trading settings'):
        x, y = st.columns(2)
        aum = x.select_slider('Money managed', [1e7, 3e7, 1e8, 3e8, 1e9, 3e9], value=1e8, format_func=lambda v: fmt(v, 'usd'), help='More money = more price impact')
        speed = y.slider('Traded per week', 0.05, 1.0, 0.25, 0.05, format='percent', help='Share of the way to the new target positions. 25% matches a 20-day signal.')
        vol = x.slider('Target volatility', 0.05, 0.20, 0.10, 0.01, format='percent')
        rm = y.selectbox('Remove styles', ['unintended', 'all', 'none'], help='unintended: remove the known styles that are not the family of the strategy')
        ui.caption('The defaults are those of the pipeline (stages 08 and 09). Another setting is another trial.')
    if go:
        editor.save(FOLDER, name)
        st_ = {'aum': aum, 'trade_rate': speed, 'target_vol': vol, 'remove_styles': rm}
        ui.JOBS.pop(TEST, None)
        ui.job_start(EVAL, ['evaluate', name, '--settings', json.dumps(st_)], ds.name)
        st.rerun()

    s = ui.job_view(EVAL, f'Evaluating {ui.JOBS[EVAL]["args"][1]}' if EVAL in ui.JOBS else '')
    if s == 'done' and ui.JOBS[EVAL]['args'][1] == name:
        eid = ui.job_answer(EVAL)['id']
        res = evaluate.read_json(ds.lab / 'evaluations' / eid / 'result.json')
        with st.container(border=True):
            v = evaluate.verdict(res, n['trials'])
            m = res['pnl']['metrics']
            st.markdown(f'**Evaluated.** Sharpe {fmt(m["sharpe"])} after costs, mean IC {fmt(res["predictive"]["mean_ic"], "ic")}. {ui.score_line(v)}.')
            if st.button('Open the full report', type='primary'):
                st.session_state['eval_id'] = eid
                st.switch_page(pages['strategy'])
    elif s == 'none':
        done = [r for r in evaluate.evaluations(ds.lab) if r['name'] == name]
        if done:
            ui.caption(f'Evaluated {len(done)} time(s) on {ds.name}, last on {done[0]["when"][:16].replace("T", " ")}: Sharpe {fmt(done[0]["pnl"]["metrics"]["sharpe"])}.')
            if st.button('Open the last report'):
                st.session_state['eval_id'] = done[0]['id']
                st.switch_page(pages['strategy'])
    with test_box:
        s = ui.job_view(TEST, f'Testing {job["args"][1]}' if job else '')
        if s == 'done' and mine:
            st.markdown('**' + (f'No bug found.** {ans["seconds"]:.0f} s' if ans['ok'] else 'There is a bug.**')
                        + ('' if state['code'] == job.get('code') else ' · *the code changed since this test*'))
            rows = [(c['status'], c['name'], c['text'] + (f' (line {c["line"]})' if c['line'] else '')) for c in ans['checks']]
            look, passed = [r for r in rows if r[0] != 'pass'], [r for r in rows if r[0] == 'pass']
            if look:
                ui.checks(look, narrow=True)
            if passed:                                               # folded, so that Evaluate stays on the screen
                with st.expander(f'✓ {len(passed)} checks passed'):
                    ui.checks(passed, narrow=True)

if mine and ans and ans.get('preview'):
    p = ans['preview']
    st.markdown('## What the signal looks like')
    ui.caption('No return is used here, so looking at it cannot bias you.' + ('' if name == p['name'] else f' For a model: the feature with the most holes, <b>{p["name"]}</b>.'))
    g = ui.grid(5, 'preview')
    with next(g):
        f = ui.fig(250, hover='closest')
        f.add_bar(x=p['hist']['x'], y=p['hist']['n'], marker_color=P['blue'], hovertemplate='%{x:.3g}: %{y:,}<extra></extra>')
        f.update_layout(bargap=0.04, barcornerradius=0)
        ui.chart('Values', f, 'All raw values (the most extreme 1% is cut).', 'One bell or one slope is normal. Two separate hills or a wall at one value often shows a bug, or a yes/no signal.')
    with next(g):
        f = ui.fig(250)
        ui.line(f, p['coverage']['date'], p['coverage']['all'], 'investable stocks', 'orange', 1.5, 'dot')
        ui.line(f, p['coverage']['date'], p['coverage']['n'], 'with a value')
        ui.chart('Coverage', f, 'Stocks with a value, per day.', 'The empty start is the length of your longest window. A hole later is a data problem.')
    with next(g):
        f = ui.fig(250)
        for k, (t, y) in enumerate(p['stocks'].items()):
            ui.line(f, y['date'], y['x'], t, ui.SERIES[k], 1.5)
        ui.chart('Three stocks', f, 'The raw value over time.', 'Fast zigzags mean many trades, so high costs. Slow waves are cheap to trade.')
    with next(g):
        st.markdown(f'### On {p["last"]["date"]}')
        q = pd.DataFrame({'highest': [f'{t}  {x:.3g}' for t, x in p['last']['high']], 'lowest': [f'{t}  {x:.3g}' for t, x in p['last']['low']]})
        st.dataframe(q, hide_index=True, width='stretch')
        ui.caption('Do these names make sense for your idea?')
    with next(g):
        if p['similar']:
            f = ui.fig(250, hover='closest')
            f.add_bar(y=[t for t, _ in p['similar']], x=[r for _, r in p['similar']], orientation='h', marker_color=P['blue'],
                      hovertemplate='%{y}: %{x:+.2f}<extra></extra>')
            f.update_yaxes(autorange='reversed')
            f.update_xaxes(range=[-1, 1])
            ui.chart('Closest features', f, 'Rank correlation across stocks, average over the dates.', 'Near +1 or −1: you rebuilt this feature. The new part of your idea is then very small.')

st.markdown('## What can I write?')
t1, t3, t4 = st.tabs(['Functions', 'The parts of a file', 'Machine learning'])
with t1:
    st.markdown('''
`d['name']` is a column: one number per stock and day. You combine columns with `+ - * / **`, compare them with `> <`, join conditions with `& | ~`.

| Along the past of one stock | | Across the stocks of one day | |
|---|---|---|---|
| `.ts_mean(w)` `.ts_sum(w)` `.ts_std(w)` | over the last w days | `.cs_zscore()` | (x − mean) / std of the day |
| `.ts_max(w)` `.ts_min(w)` `.ts_median(w)` | | `.cs_rank()` | from −1 (lowest) to +1 (highest) |
| `.ts_lag(k)` `.ts_delta(k)` `.ts_return(k)` | k days ago, change since, growth since | `.cs_demean()` `.cs_mean()` | minus the mean of the day |
| `.ts_zscore(w)` `.ts_rank(w)` | unusual for THIS stock? | `.cs_neutralise(a, b)` | what a and b do not explain |
| `.ts_ema(half_life)` `.ts_skew(w)` `.ts_corr(other, w)` | | | |

**Also:** `.log() .exp() .sqrt() .sign() .tanh() .clip(a, b) .fill(0)`, `abs(x)`, and `(condition).then(a, b)` = a where true, b elsewhere.

**Other data:** `d.source('us_prices', 'close', only='TLT')` reads a source of the page Data: the last value known at the close.

**Ways out:** `d['x'].wide()` gives a pandas table (dates × stocks), and you may return a pandas table. A polars expression works too: `return pl.col('logret').rolling_max(21).over('ticker')`.
''')
with t3:
    st.markdown('''
| Name | Must | What for |
|---|---|---|
| `FAMILY` | yes | Group of ideas. If it is a known style (`momentum`, `reversal`, `low_volatility`, `illiquidity`), the portfolio keeps this style and removes the others. |
| `SIGN` | yes | −1: a high value should predict a low return. +1: a high value should predict a high return. |
| `INTUITION`, `REFERENCE` | yes | Why it should work. Written **before** the numbers, so you cannot invent the story after. |
| `signal(d)` | yes | Returns one column. |
| `TRANSFORM` | no | Raw value → score: `zscore_tanh` (default), `zscore_clip`, `rank`, `decile`. |
| `GRID` | no | Other values of the parameters, e.g. `{'days': [3, 5, 10]}`. Shows if the result is a plateau or a spike. Each one is a trial. |
''')
with t4:
    st.markdown('''
Set `KIND = 'model'`, list the `FEATURES`, and return one scikit-learn estimator, or a list of them (simplest first), from `model()`. The lab does the dangerous part for you:

- each year is predicted by a model fitted **only on earlier years**, with a gap of 37 days so that no label overlaps,
- the choice inside your list uses past data only, and prefers the simple one when the scores are close,
- the result is compared with a plain linear regression, and the report opens the black box: importance, shape, interactions.

Press **New** and choose a template that starts with **ML**.
''')

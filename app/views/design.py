'''Design: write a strategy, test it until there is no bug, evaluate it.'''
import json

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

ui.caption('Write the idea → <b>Test</b> until there is no bug (free: no performance is shown, no trial is counted) → <b>Evaluate</b> (one trial).')
name = editor.bar(FOLDER, STRATEGIES, 'strategy')
if not name:
    st.info('No strategy yet. Press **New** and start from a template.')
    st.stop()

code_col, side = st.columns([3, 2], gap='large')
job, ans = ui.JOBS.get(TEST), ui.job_answer(TEST)
mine = job and job['args'][1] == name                                 # the last test is about the open file
bad = next((c for c in (ans or {}).get('checks', []) if c['status'] == 'fail'), None) if mine else None
with code_col:
    state = editor.edit(FOLDER, name, bad and bad['line'], bad['text'] if bad else '')
    editor.status(state)

with side:
    a, b, c = st.columns(3)
    busy = ui.job_running(TEST) or ui.job_running(EVAL)
    if a.button('Save', width='stretch', disabled=state['saved']):
        editor.save(FOLDER, name)
        st.rerun()
    if b.button('Test', type='secondary', width='stretch', disabled=busy or state['conflict'], help='Looks for bugs. As often as you like.'):
        editor.save(FOLDER, name)
        ui.JOBS.pop(EVAL, None)                                       # an old answer next to a new one confuses
        ui.job_start(TEST, ['test', name], ds.name)
        st.rerun()
    if mine and 'code' not in job:
        job['code'] = state['code']                                   # what was tested: an edit after it needs a new test
    go = c.button('Evaluate', type='primary', width='stretch', disabled=busy or state['conflict'], help='All the statistics. Counts as a trial.')
    with st.expander('Trading settings'):
        x, y = st.columns(2)
        aum = x.select_slider('Money managed', [1e7, 3e7, 1e8, 3e8, 1e9, 3e9], value=1e8, format_func=lambda v: fmt(v, 'usd'), help='More money = more price impact')
        speed = y.slider('Traded per week', 0.05, 1.0, 0.25, 0.05, format='percent', help='Share of the way to the new target book. 25% matches a 20-day signal.')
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
    if s != 'running':
        s = ui.job_view(TEST, f'Testing {job["args"][1]}' if job else '')
        if s == 'done' and mine:
            st.markdown('**' + (f'No bug found.** {ans["seconds"]:.0f} s' if ans['ok'] else 'There is a bug.**')
                        + ('' if state['code'] == job.get('code') else ' · *the code changed since this test*'))
            ui.checks([(c['status'], c['name'], c['text'] + (f' (line {c["line"]})' if c['line'] else '')) for c in ans['checks']], narrow=True)
        elif s == 'none' and EVAL not in ui.JOBS:
            st.markdown('**What the test looks for**')
            ui.checks([('todo', 'It runs', 'an error shows the message and the line, in the margin of the editor'),
                       ('todo', 'No look at the future', 'the values are computed again without the later data: they must not change'),
                       ('todo', 'Coverage and values', 'enough stocks, no constant day, no crazy outlier'),
                       ('todo', 'Something new', 'is it a copy of a feature that you already have?')], narrow=True)

if mine and ans and ans.get('preview'):
    p = ans['preview']
    st.markdown('## What the signal looks like')
    ui.caption('No return is used here, so looking at it cannot bias you.' + ('' if name == p['name'] else f' For a model: the feature with the most holes, <b>{p["name"]}</b>.'))
    a, b, c = st.columns(3)
    with a:
        f = ui.fig(250, hover='closest')
        f.add_bar(x=p['hist']['x'], y=p['hist']['n'], marker_color=P['blue'], hovertemplate='%{x:.3g}: %{y:,}<extra></extra>')
        f.update_layout(bargap=0.04, barcornerradius=0)
        ui.chart('Values', f, 'All raw values (the most extreme 1% is cut).', 'One bell or one slope is normal. Two separate hills or a wall at one value often shows a bug, or a yes/no signal.')
    with b:
        f = ui.fig(250)
        ui.line(f, p['coverage']['date'], p['coverage']['all'], 'investable stocks', 'orange', 1.5, 'dot')
        ui.line(f, p['coverage']['date'], p['coverage']['n'], 'with a value')
        ui.chart('Coverage', f, 'Stocks with a value, per day.', 'The empty start is the length of your longest window. A hole later is a data problem.')
    with c:
        f = ui.fig(250)
        for k, (t, g) in enumerate(p['stocks'].items()):
            ui.line(f, g['date'], g['x'], t, ui.SERIES[k], 1.5)
        ui.chart('Three stocks', f, 'The raw value over time.', 'Fast zigzags mean many trades, so high costs. Slow waves are cheap to trade.')
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f'### On {p["last"]["date"]}')
        q = pd.DataFrame({'highest': [f'{t}  {x:.3g}' for t, x in p['last']['high']], 'lowest': [f'{t}  {x:.3g}' for t, x in p['last']['low']]})
        st.dataframe(q, hide_index=True, width='stretch')
        ui.caption('Do these names make sense for your idea?')
    with b:
        if p['similar']:
            f = ui.fig(250, hover='closest')
            f.add_bar(y=[t for t, _ in p['similar']], x=[r for _, r in p['similar']], orientation='h', marker_color=P['blue'],
                      hovertemplate='%{y}: %{x:+.2f}<extra></extra>')
            f.update_yaxes(autorange='reversed')
            f.update_xaxes(range=[-1, 1])
            ui.chart('Closest features', f, 'Rank correlation across stocks, average over the dates.', 'Near +1 or −1: you rebuilt this feature. The new part of your idea is then very small.')

st.markdown('## What can I write?')
t1, t2, t3, t4 = st.tabs(['Functions', 'Features', 'The parts of a file', 'Machine learning'])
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

**Ways out:** `d['x'].wide()` gives a pandas table (dates × stocks), and you may return a pandas table. A polars expression works too: `return pl.col('logret').rolling_max(21).over('ticker')`.
''')
with t2:
    from src.lab.features import describe
    q = st.text_input('Search', placeholder='volatility', key='feat_q', label_visibility='collapsed')
    names = [c for c in ds.lf.collect_schema().names() if c not in ('ticker', 'date')]
    tab = [{'feature': c, 'group': describe(c)[0], 'what it is': describe(c)[1], 'from': 'stage 03'} for c in names]
    tab = [{'feature': c, 'group': m.GROUP, 'what it is': m.DESCRIPTION, 'from': 'you'} for c, m in ds.custom[1].items()] + tab
    tab = [r for r in tab if q.lower() in ' '.join(r.values()).lower()]
    st.dataframe(pd.DataFrame(tab), hide_index=True, width='stretch', height=300)
    st.page_link(pages['features'], label='Add a feature of your own')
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

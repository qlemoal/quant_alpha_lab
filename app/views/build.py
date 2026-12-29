'''Build a book: choose evaluated strategies, set their share of the risk, backtest the sum.'''
import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import fmt

from src.lab import book, evaluate

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']
src = book.sources(ds)
SAVE = f'build_{ds.name}'
rows = {f'eval:{r["id"]}': r for r in evaluate.evaluations(ds.lab)}
bs = {b['name']: b for b in book.books(ds)}
ui.track('book', (1, 2, 3))

if st.session_state.get('go_build') in bs:                   # "Change the members" on the page My books
    b = bs[st.session_state.pop('go_build')]
    st.session_state['build_name'], st.session_state['build_members'] = b['name'], [k for k in b['members'] if k in src]
    st.session_state['build_shares'] = {k: 100 * v for k, v in b['members'].items()}
if not rows and not any(s.startswith('run:') for s in src):
    st.info('A book is made of evaluated strategies, and there is none on this dataset yet.')
    st.page_link(pages['design'], label='Design a strategy')
    st.stop()

left, mid, right = st.columns([2.7, 1.5, 1.7], gap='medium')
with left:
    st.markdown('### 1 · Choose the members')
    keep = [s for s in st.session_state.get('build_members', []) if s in src]
    t = pd.DataFrame([{'in': s in keep, 'strategy': src[s].split(' · ')[-1], 'checks': f'{sum(v[0] == "pass" for v in evaluate.verdict(r, n["trials"]))} / {len(evaluate.verdict(r, n["trials"]))}',
                       'IC': r['predictive']['mean_ic'], 'Sharpe alone': r['pnl']['metrics']['sharpe'], 'cost / yr': 100 * r['pnl']['metrics']['cost_ann'], 'family': r['family'].replace('_', ' '), 'source': s} for s, r in rows.items()])
    picked = []
    if len(t):
        num = st.column_config.NumberColumn
        e = st.data_editor(t, hide_index=True, width='stretch', disabled=[c for c in t if c != 'in'], key=f'members_{ds.name}_{"-".join(keep)}',
                           column_config={'in': st.column_config.CheckboxColumn('use', width='small'), 'IC': num(format='%.3f'), 'Sharpe alone': num(format='%.2f'), 'cost / yr': num(format='%.1f %%'), 'source': None})
        picked = e[e['in']]['source'].tolist()
    ui.caption('Your evaluated strategies. A weak Sharpe alone is not a reason to refuse: look at the correlations on the right.')
    other = [s for s in src if s.startswith('run:')]
    if other:
        with st.expander('Use a pipeline run as a member', expanded=any(s in keep for s in other)):
            picked += st.multiselect('Pipeline runs', other, default=[s for s in keep if s in other], format_func=lambda s: src[s].split(' · ')[-1], key=f'runs_{ds.name}_{"-".join(keep)}')

with mid:
    st.markdown('### 2 · Set the shares')
    parts = {}
    if not picked:
        ui.caption('Tick at least one strategy on the left.')
    else:
        old = st.session_state.get('build_shares', {})
        shares = [old[s] for s in picked] if all(s in old for s in picked) else [100 / len(picked)] * len(picked)
        q = st.data_editor(pd.DataFrame({'share': np.round(np.array(shares) / sum(shares) * 100, 1), 'member': [src[s].split(' · ')[-1] for s in picked]}), hide_index=True, disabled=['member'],
                           width='stretch', key='shares_' + '_'.join(picked), column_config={'share': st.column_config.NumberColumn('risk, %', width='small', min_value=0.0, max_value=100.0, step=1.0)})
        parts = {s: float(w) for s, w in zip(picked, q['share']) if w and w > 0}
        ui.caption('Click a number to change it. It is a share of the <b>risk</b>, not of the money: each member is first scaled to the same volatility. The shares are scaled to add up to 100%. '
                   '<b>Equal shares are hard to beat</b>: a clever weight learned from a few years is mostly noise.')

with right:
    st.markdown('### Are they different bets?')
    ids = [s for s in picked if s in rows]
    if len(ids) < 2:
        ui.caption('With two strategies or more, you see here how much they repeat each other.')
    else:
        R = pd.DataFrame({s: pd.read_parquet(ds.lab / 'evaluations' / s.split(':')[1] / 'returns.parquet').assign(
            net=lambda x: (1 + x.gross_ret) * (1 - x.cost) - 1).set_index('date')['net'] for s in ids}).dropna()
        c, lab = R.corr().to_numpy(), [src[s].split(' · ')[-1] for s in ids]
        f = ui.corr_fig(c, lab)
        st.plotly_chart(f, width='stretch', config={'displayModeBar': False}, key='build_corr')
        w = np.array([parts.get(s, 0.0) for s in ids])
        if w.sum() > 0:
            st.markdown(f'**{book.bets_text(w.sum() ** 2 / (w @ c @ w), len(ids))}**, with these shares.')
        ui.caption('Correlation of the daily returns. Near 1: the same bet twice. No Sharpe of the mix is shown before you build: '
                   'if you could see it move with the shares, you would fit the past without a trial being counted.')

st.markdown('### 3 · Build')
a, b, c = st.columns([2, 1, 4], vertical_alignment='bottom')
name = a.text_input('Name of the book', placeholder='for example: core', key='build_name', help='An existing name makes a new version. The old one stays in the history.')
if b.button('Build', type='primary', width='stretch', disabled=not name or not parts or ui.job_running(SAVE)):
    ui.job_start(SAVE, ['savebook', name] + [x for s, w in parts.items() for x in ('--part', f'{s}={w / 100}')], ds.name)
    st.rerun()
c.markdown(f'<div class="caption">{"A new version of <b>" + ui.esc(name) + "</b>. " if name in bs else ""}The lab adds the positions of the members, cancels opposite trades, scales the sum to 10% volatility (or less, if that needs more than 4× leverage) and backtests it with all costs. '
           'A new composition counts as 1 trial.</div>', unsafe_allow_html=True)
if ui.job_view(SAVE, 'Building the book') == 'done':
    done = ui.job_answer(SAVE)['name']
    m = next(b for b in book.books(ds) if b['name'] == done)['report']['metrics']
    st.success(f'Book **{done}** is ready. Sharpe {fmt(m["sharpe"])} after costs.')
    if st.button('Open the book', type='primary'):
        st.session_state['go_book'] = done
        ui.JOBS.pop(SAVE)
        for k in ('build_members', 'build_shares'):
            st.session_state.pop(k, None)
        st.switch_page(pages['books'])

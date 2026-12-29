'''My books: one portfolio of strategies at a time.'''
import numpy as np
import pandas as pd
import report
import streamlit as st
import ui
from ui import P, fmt

from src.lab import book

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']
src = book.sources(ds)
ui.track('book', (4,))
ui.caption('A <b>book</b> is a portfolio of strategies. Their positions are added, so opposite trades cancel, and the sum is traded as one.')


def short(s):
    return src.get(s, s).split(' · ')[-1]


bs = {b['name']: b for b in book.books(ds)}
if not bs:
    st.info('No book on this dataset yet. A book is a portfolio of evaluated strategies.')
    st.page_link(pages['build'], label='Build a book')
else:
    if st.session_state.get('go_book') in bs:
        st.session_state['book_pick'] = st.session_state.pop('go_book')
    top, b1, b2 = st.columns([4, 1, 1], vertical_alignment='bottom')
    name = top.selectbox('Book', list(bs), key='book_pick')
    if b1.button('Change the members', width='stretch'):
        st.session_state['go_build'] = name
        st.switch_page(pages['build'])
    if b2.button('Add a strategy', width='stretch', type='primary'):
        st.session_state['go_ref'] = f'book:{name}'
        st.switch_page(pages['addvalue'])
    B = bs[name]
    rep = B['report']
    r = pd.read_parquet(ds.lab / 'books' / name / 'returns.parquet')
    r['date'] = pd.to_datetime(r['date'])
    r = r.set_index('date')
    r['net'] = (1 + r['gross_ret']) * (1 - r['cost']) - 1
    report.headline(rep)
    m = rep['metrics']
    report.why_low_vol(rep, B['settings'], ds.lab / 'books' / name / 'weights.parquet')
    mm = rep.get('members')
    v = book.verdict_book(B, n['trials'])
    cells = ui.grid(3, 'book_top')
    with next(cells):
        st.markdown(f'### {ui.score_line(v)}')
        ui.checks(v, narrow=True)
    with next(cells):
        report.growth(r, 'book')
    with next(cells):
        st.markdown('### Who is inside')
        t = pd.DataFrame([{'member': short(k), 'share you gave': 100 * s, 'risk it takes': 100 * (mm['risk'][mm['names'].index(k)] if mm and 'risk' in mm else 1.0),
                           'Sharpe alone': mm['sharpe'][mm['names'].index(k)] if mm else rep['metrics']['sharpe']} for k, s in B['members'].items()])
        pct = st.column_config.NumberColumn(format='%.0f %%')
        st.dataframe(t, hide_index=True, width='stretch', column_config={'share you gave': pct, 'risk it takes': pct, 'Sharpe alone': st.column_config.NumberColumn(format='%.2f')})
        ui.caption(f'"Risk it takes" is above the share when a member moves together with the others. "Sharpe alone" uses the dates of the book ({m["start"]} → {m["end"]}), '
                   'so it can differ from the report of the strategy.')
        if mm:
            c = np.array(mm['corr'])
            lab = [short(k) for k in mm['names']]
            f = ui.corr_fig(c, lab)
            ui.chart('Correlation of the members', f, 'Daily returns, after costs. Near 0 = good company.')
        evals = [k for k in B['members'] if k.startswith('eval:')]
        if evals:
            one = st.selectbox('Open the report of a member', evals, format_func=short, index=None, placeholder='choose', key=f'open_{name}')
            if one:
                st.session_state['eval_id'] = one.split(':')[1]
                del st.session_state[f'open_{name}']
                st.switch_page(pages['strategy'])
        with st.expander(f'History ({len(B["history"])} version{"s" * (len(B["history"]) > 1)})'):
            for h in reversed(B['history']):
                st.markdown(f'**{h["when"][:16].replace("T", " ")}** · ' + ' + '.join(f'{s:.0%} {short(k)}' for k, s in h['members'].items()))
    t = st.tabs(['Members and time', 'Risk and factors', 'Costs and size', 'Holdout'])
    with t[0]:
        g = ui.grid(4, 'book_time')
        f = ds.lab / 'books' / name / 'members.parquet'
        if f.exists():
            with next(g):
                M = pd.read_parquet(f).set_index('date')
                M.index = pd.to_datetime(M.index)
                ui.growth({'BOOK': (r['net'], 'blue'), **{short(k): (M[k], [c for c in ui.SERIES if c != 'blue'][i % 7]) for i, k in enumerate(M.columns)}},
                          'The book and its members', 'Each member alone, with the same target volatility and all costs.',
                          'The book should be smoother than its members. "Same risk" makes the slopes comparable.', 'members', same_risk=True)
        with next(g):
            report.luck_sharpe(rep, 'b')
        with next(g):
            report.regimes(rep, 'b')
        with next(g):
            report.months(rep, 'b')
    with t[1]:
        g = ui.grid(2, 'book_risk')
        with next(g):
            report.factors(rep, 'b')
        with next(g):
            report.under_water(r['net'], rep, 'b')
    with t[2]:
        report.costs(rep, 'b')
    with t[3]:
        report.holdout(ds, 'book', name, rep, r['net'])

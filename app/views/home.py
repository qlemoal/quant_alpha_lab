'''Home: the way of working, every strategy evaluated so far, the books.'''
import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import P, fmt

from src.lab import evaluate

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']

st.markdown('### Path A · One strategy, alone')
ui.track('strategy', ())
st.markdown('### Path B · One book, made of the strategies that you keep')
ui.track('book', ())
links = st.columns(6)
for col, (k, t) in zip(links, (('data', 'See my data'), ('features', 'Make a feature'), ('design', 'Design a strategy'), ('build', 'Build a book'), ('addvalue', 'Add a strategy to a book'), ('guide', 'Guide'))):
    col.page_link(pages[k], label=t)
with st.expander('What is what? From a file on the disk to a book', expanded=not evaluate.evaluations(ds.lab)):
    ui.words()
    ui.caption('Each word is made of the one before. <b>Pipeline run</b> (menu More): the older way, scripts in a terminal that blend many signals and give one set of positions. A run can be a member of a book.')

rows = evaluate.evaluations(ds.lab)
st.markdown(f'## Strategies evaluated on {ds.name}')
if not rows:
    st.info('Nothing evaluated on this dataset yet. Open **Design a strategy**, take a template, press **Test**, then **Evaluate**. '
            'New here? The **Guide** shows the whole path with a worked example.')
else:
    t = []
    for r in rows:
        v = evaluate.verdict(r, n['trials'])
        m, q = r['pnl']['metrics'], r['predictive']
        lo, hi = m.get('sharpe_ci95') or (None, None)
        t.append({'strategy': r['name'], 'kind': 'ML model' if r['kind'] == 'model' else 'rule', 'family': r['family'],
                  'checks': f'{sum(s == "pass" for s, *_ in v)} / {len(v)}', 'p': evaluate.adjusted_p(q['p_rw'], q['k'], n['trials']),
                  'IC': q['mean_ic'], 'Sharpe': m.get('sharpe'), 'low': lo, 'high': hi, 'return': 100 * (m.get('ann_return') or np.nan),
                  'drawdown': 100 * (m.get('max_drawdown') or np.nan), 'cost': 100 * (m.get('cost_ann') or np.nan),
                  'alpha t': (r['pnl']['factors'] or {}).get('alpha_t'),
                  'holdout': 'opened' if (ds.lab / 'evaluations' / r['id'] / 'holdout.json').exists() else 'locked', 'when': r['when'][:16].replace('T', ' '), 'id': r['id']})
    t = pd.DataFrame(t)
    num = st.column_config.NumberColumn
    ev = st.dataframe(t, hide_index=True, width='stretch', on_select='rerun', selection_mode='multi-row', key='home_table',
                      column_config={'p': num('p, all trials', format='%.3f', help='Below 0.05 = not luck, after ALL the trials so far on this dataset'),
                                     'IC': num('mean IC', format='%.3f'), 'Sharpe': num(format='%.2f', help='After costs, search period'),
                                     'low': num('95% low', format='%.2f'), 'high': num('95% high', format='%.2f'), 'return': num('return / yr', format='%.1f %%'),
                                     'drawdown': num('max drawdown', format='%.1f %%'), 'cost': num('cost / yr', format='%.1f %%'), 'alpha t': num('alpha t', format='%.1f', help='t-stat of the return left after the market and the styles'),
                                     'id': None})
    ui.caption('Search period only, after costs. The p-values are computed again with the number of trials of today, so they get worse while you search. '
               'Select one row to open it, or several to compare them.')
    ids = t.iloc[ev.selection.rows]['id'].tolist()
    if len(ids) == 1 and st.button('Open the full report', type='primary'):
        st.session_state['eval_id'] = ids[0]
        st.switch_page(pages['strategy'])
    if len(ids) > 1:
        ids = ids[:6]
        R = pd.DataFrame({i: pd.read_parquet(ds.lab / 'evaluations' / i / 'returns.parquet').assign(
            net=lambda x: (1 + x.gross_ret) * (1 - x.cost) - 1).set_index('date')['net'] for i in ids}).dropna()
        a, b = st.columns([3, 2])
        with a:
            ui.growth({i.split('__')[0] + (f' {i.split("__")[1][:4]}' if sum(j.split('__')[0] == i.split('__')[0] for j in ids) > 1 else ''): R[i] for i in ids},
                      'Growth of 100 $, after costs', 'Same dates for all, search period.', '"Same risk" makes the slopes comparable.', 'home', same_risk=True)
        with b:
            c = R.corr().to_numpy()
            names = [i.split('__')[0] for i in ids]
            f = ui.fig(340, hover='closest')
            f.add_heatmap(z=c, x=names, y=names, zmin=-1, zmax=1, colorscale=ui.diverging(), text=np.round(c, 2), texttemplate='%{text}', showscale=False)
            f.update_yaxes(autorange='reversed')
            ui.chart('Correlation of the daily returns', f, 'Near 1: the same bet twice. Near 0: they can add to each other.')

from src.lab import book  # noqa: E402

bs = book.books(ds)
st.markdown(f'## Books on {ds.name}')
if not bs:
    ui.caption('None yet. A book is a portfolio of the strategies above.')
    st.page_link(pages['build'], label='Build a book')
for b in bs:
    m = b['report']['metrics']
    with st.container(border=True):
        a, k1, k2, k3, k4, go = st.columns([4, 1, 1, 1, 1, 1], vertical_alignment='center')
        inside = ' + '.join(f'{v:.0%} {k.split(":")[1].split("__")[0]}' for k, v in b['members'].items())
        a.markdown(f'**{b["name"]}**  \n{inside}')
        k1.metric('Sharpe', fmt(m['sharpe']))
        k2.metric('Return / yr', fmt(m['ann_return'], 'pct'))
        k3.metric('Max drawdown', fmt(m['max_drawdown'], 'pct'))
        k4.metric('Members', len(b['members']))
        if go.button('Open', key=f'open_{b["name"]}', width='stretch'):
            st.session_state['go_book'] = b['name']
            st.switch_page(pages['books'])

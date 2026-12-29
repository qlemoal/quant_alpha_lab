'''Add a strategy: is the book better with it than without it?'''
import json

import numpy as np
import pandas as pd
import report
import streamlit as st
import ui
from ui import P, fmt

from src.lab import book
from src.lab.dataset import read_json

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']
src = book.sources(ds)
KEY, SAVE = f'value_{ds.name}', f'save_{ds.name}'
NOT_RESEARCH = ('cheat', 'placebo', '_dev', '_test')
ui.track('book', (5,))
ui.caption('One question: <b>is the book better with the new strategy than without it?</b> A weak strategy that earns at other times can be worth more than a strong one that repeats the book.')


def saved(key, pages):
    st.success(f'Book "{ui.job_answer(key)["name"]}" saved.')
    if st.button('Open the book'):
        st.session_state['go_book'] = ui.job_answer(key)['name']
        ui.JOBS.pop(key)
        st.switch_page(pages['books'])


base = [s for s in src if not (s.startswith('run:') and any(w in s for w in NOT_RESEARCH))]
cands = [s for s in base if s.startswith('eval:')]
if not cands:
    st.info('First evaluate a strategy on the page **Design**. Then you can test it against a book here.')
elif len(base) < 2:
    st.info('You need a book to compare with. Build one first.')
    st.page_link(pages['build'], label='Build a book')
else:
    inside = {f'book:{b["name"]}': set(b['members']) for b in book.books(ds)}       # a member cannot be added twice
    want, ref0 = st.session_state.pop('go_cand', None), st.session_state.pop('go_ref', None)
    if want in cands:                                                               # from a report: take a book that does not have it
        st.session_state['cand_pick'] = want
        if ref0 is None and want in inside.get(st.session_state.get('ref_pick') or next(iter(inside), ''), ()):
            ref0 = next((k for k, m in inside.items() if want not in m), None)
    refs = sorted(base, key=lambda s: ('book:', 'run:', 'eval:').index(s[:s.index(':') + 1]))
    if ref0 in refs:
        st.session_state['ref_pick'] = ref0
    elif st.session_state.get('ref_pick') not in refs:
        st.session_state['ref_pick'] = refs[0]
    a, b, c, d = st.columns([3, 3, 2, 1], vertical_alignment='bottom')
    ref = a.selectbox('Your book', refs, format_func=lambda s: src[s], key='ref_pick', help='A saved book, a pipeline run, or one strategy')
    new = [s for s in cands if s != ref and s not in inside.get(ref, ())]
    if not new:
        st.info('Every evaluated strategy is already in this book. Design a new one, or choose another book.')
        st.stop()
    if st.session_state.get('cand_pick') not in new:
        st.session_state['cand_pick'] = new[0]
    cand = b.selectbox('New strategy', new, format_func=lambda s: src[s], key='cand_pick', help='The candidate: an evaluated strategy that is not in this book')
    share = c.select_slider('Risk given to the new strategy', ['automatic'] + [f'{int(100 * x)}%' for x in book.SHARES[1:-1]], value='automatic',
                            help='automatic = half of the share that was best in the past. The best one is always too optimistic.')
    if d.button('Compare', type='primary', width='stretch', disabled=ui.job_running(KEY)):
        ui.job_start(KEY, ['addvalue', '--book', ref, '--cand', cand] + ([] if share == 'automatic' else ['--share', str(float(share[:-1]) / 100)]), ds.name)
        st.rerun()
    state = ui.job_view(KEY, 'Backtesting the book with 0% to 100% of the candidate')
    r = read_json(ds.lab / 'added_value' / f'{ref}__{cand}.json'.replace(':', '-'))
    if r is None and state != 'running':
        st.markdown('This pair was not compared yet. Press **Compare**.')
        past = [q for q in map(read_json, sorted((ds.lab / 'added_value').glob('*.json'))) if q and q['cand'] in cands and q['book'] in base]
        if past:
            st.markdown('### Comparisons you already made')
            for q in past:
                x, y, z = st.columns([5, 5, 1], vertical_alignment='center')
                x.markdown(f'**{src[q["cand"]].split(" · ")[-1]}** into **{src[q["book"]].split(" · ")[-1]}**')
                y.markdown(f'Sharpe {q["reports"]["book"]["metrics"]["sharpe"]:.2f} → {q["reports"]["mix"]["metrics"]["sharpe"]:.2f} from {q["start"][:4]} · {ui.score_line(book.verdict(q))}')
                if z.button('Open', key=f'past_{q["cand"]}_{q["book"]}', width='stretch'):
                    st.session_state['go_cand'], st.session_state['go_ref'] = q['cand'], q['book']
                    st.rerun()
    if r and state != 'running':
        v = book.verdict(r)
        A, M, K = (r['reports'][k]['metrics'] for k in ('book', 'mix', 'candidate'))
        bad = sum(x[0] == 'fail' for x in v)
        st.markdown(f'## {"Refuse it" if bad else "Add it" if all(x[0] == "pass" for x in v) else "You can add it, but read the marks !"}: {ui.score_line(v)}')
        ui.pills(f'{fmt(r["share"], "pct")} of the risk to the new strategy', f'{r["start"]} → {r["end"]}, before the holdout', f'computed {r["when"][:16].replace("T", " ")}')
        a, b = st.columns([1, 1], gap='large')
        with a:
            ui.checks(v)
        with b:
            t = pd.DataFrame({'': ['Sharpe', 'Return / yr', 'Volatility', 'Max drawdown', 'Cost / yr', 'Turnover / yr'],
                              'book': [fmt(A['sharpe']), fmt(A['ann_return'], 'pct'), fmt(A['ann_vol'], 'pct'), fmt(A['max_drawdown'], 'pct'), fmt(A['cost_ann'], 'pct'), fmt(A['annual_turnover']) + '×'],
                              'new strategy': [fmt(K['sharpe']), fmt(K['ann_return'], 'pct'), fmt(K['ann_vol'], 'pct'), fmt(K['max_drawdown'], 'pct'), fmt(K['cost_ann'], 'pct'), fmt(K['annual_turnover']) + '×'],
                              'together': [fmt(M['sharpe']), fmt(M['ann_return'], 'pct'), fmt(M['ann_vol'], 'pct'), fmt(M['max_drawdown'], 'pct'), fmt(M['cost_ann'], 'pct'), fmt(M['annual_turnover']) + '×']})
            st.dataframe(t, hide_index=True, width='stretch')
            ui.caption('Same dates and same cost model for the three. "Together" is a new backtest of the added positions, not an average of returns.')
            old = ref.split(':')[1] if ref.startswith('book:') else ''
            st.markdown('**Your decision.** ' + ('To refuse, do nothing: the book stays as it is.' if bad else 'Add it, or do nothing: the book stays as it is.'))
            nm = st.text_input('Save as book', value=old, placeholder='core', key=f'save_name_{ref}_{cand}', help='The same name makes a new version of the book. The old composition stays in its history. Another name keeps both books.')
            if st.button(('Add it anyway' if bad else 'Add it to the book') if nm and nm == old else 'Save the new book', type='secondary' if bad else 'primary', disabled=not nm or ui.job_running(SAVE)):
                ui.job_start(SAVE, ['savebook', nm, '--part', f'{ref}={1 - r["share"]}', '--part', f'{cand}={r["share"]}'], ds.name)
                st.rerun()
            if ui.job_view(SAVE, 'Saving the book') == 'done':
                saved(SAVE, pages)

        x = pd.to_datetime(r['returns']['date'])
        cells = ui.grid(6, 'value')
        R = pd.DataFrame({k: r['returns'][k] for k in ('book', 'candidate', 'mix')}, index=x)
        with next(cells):
            ui.growth({'together': (R['mix'], 'blue'), 'book alone': (R['book'], 'orange'), 'new strategy alone': (R['candidate'], 'violet')}, 'Growth of 100 $, after costs',
                      'Same dates, same cost model.', '"Same risk" is the fair comparison: a book with less volatility can always be scaled up.', 'value', same_risk=True)
        with next(cells):
            t = r['curve']
            f = ui.fig(320, hover='closest', xt='share of the risk given to the new strategy, %')
            ui.line(f, [f'{d_["share"]:.0%}' for d_ in t], [d_['sharpe'] for d_ in t], 'Sharpe', mode='lines+markers', marker=dict(size=8), hovertemplate='%{x}: Sharpe %{y:.2f}<extra></extra>')
            f.add_hline(y=t[0]['sharpe'], line=dict(color=P['orange'], width=1.5, dash='dot'), annotation_text='book alone', annotation_position='bottom right')
            ui.chart('How much of it?', f, f'Sharpe after costs for each share. Best in the past: {fmt(r["best_share"], "pct")}. Used here: {fmt(r["share"], "pct")}.',
                     'A round hill: the exact share does not matter much. If the top is at 5%, the candidate is a detail. If it is at 0%, it does not help. We take half of the best share, because the top of this curve was chosen with the answer in hand.')
        with next(cells):
            g = r['gain']
            f = ui.fig(290, hover='closest', xt='change of the Sharpe')
            f.add_bar(x=g['draws']['x'], y=g['draws']['n'], marker_color=[P['blue'] if u > 0 else P['orange'] for u in g['draws']['x']])
            f.update_layout(bargap=0.04, barcornerradius=0)
            f.add_vline(x=g['value'], line=dict(color=P['text'], width=1.5, dash='dot'), annotation_text='measured')
            ui.chart('Is the gain real?', f, f'Gain {fmt(g["value"], "snum")}, 95% range {fmt(g["lo"], "snum")} to {fmt(g["hi"], "snum")}. 1000 histories, the same days for both books.',
                     'Both books are measured on the same resampled days, so what they have in common cancels. That is why this range is much narrower than the range of one Sharpe. The p-value is multiplied by the number of candidates you tried on this book.')
        with next(cells):
            f = ui.fig(290)
            ui.line(f, r['corr']['roll']['date'], r['corr']['roll']['y'], 'correlation, 126 days')
            f.update_yaxes(range=[-1, 1])
            ui.chart('Is it a different bet?', ui.zero(f), f'Correlation with the book: {fmt(r["corr"]["daily"])} daily, {fmt(r["corr"]["weekly"])} weekly, {fmt(r["corr"]["positions"])} between the positions.',
                     f'Simple rule: the candidate helps if its Sharpe is above *correlation × Sharpe of the book*. Here {fmt(K["sharpe"])} against {fmt(r["needed"])}. A correlation that jumps up in bad times means that the diversification leaves when you need it.')
        with next(cells):
            f = ui.fig(290, y='.0%')
            ui.line(f, x, report.drawdown(R['book']), 'book alone', 'orange', 1.6)
            ui.line(f, x, report.drawdown(R['mix']), 'together', 'blue', 2.0)
            ui.chart('Drawdowns, before and after', f, f'On the worst 10% of the days of the book, the book makes {fmt(r["bad_days"]["book"], "pct")} and the new strategy {fmt(r["bad_days"]["cand"], "pct")} on average.',
                     'The best candidate earns something, or at least loses less, on the bad days of the book.')
        with next(cells):
            yb, ym = r['reports']['book']['years'], r['reports']['mix']['years']
            f = ui.fig(290, hover='x unified')
            f.add_bar(x=[str(d_['year']) for d_ in yb], y=[d_['sharpe'] for d_ in yb], name='book alone', marker_color=P['orange'])
            f.add_bar(x=[str(d_['year']) for d_ in ym], y=[d_['sharpe'] for d_ in ym], name='together', marker_color=P['blue'])
            ui.chart('Sharpe of each year', ui.zero(f), 'Does it help in most years, or once?')
        st.markdown('### What is new in it?')
        ab, aa, ic = r['alpha_book'], r['alpha_all'], r['ic_after_book']
        k = st.columns(4)
        k[0].metric('Alpha after the book', fmt(ab.get('alpha_ann'), 'spct'), delta=f't = {fmt(ab.get("alpha_t"))}', delta_color='off', delta_arrow='off', help='Return per year of the candidate that the book does not explain')
        k[1].metric('... and after the styles', fmt(aa.get('alpha_ann'), 'spct'), delta=f't = {fmt(aa.get("alpha_t"))}', delta_color='off', delta_arrow='off', help='Book + market + momentum, low volatility, illiquidity, reversal')
        k[2].metric('IC after the book', fmt(ic['after'], 'ic') if ic else '—', delta=f'before: {fmt(ic["before"], "ic")}, p {fmt(ic["p"], "p")}' if ic else None, delta_color='off', delta_arrow='off', help='Rank IC of the part of the score that the positions of the book do not explain')
        k[3].metric('Costs saved by adding', fmt(r['cost_saved'], 'spct'), help='Per year. Opposite trades of the book and the candidate cancel inside the same portfolio')
        ui.caption(f'The candidate gets {fmt(r["share"], "pct")} of the target and makes {fmt(r["risk_share"], "pct")} of the predicted variance of the mix. '
                   'A gain that comes mostly from saved costs is real, but it is not a new source of return.')

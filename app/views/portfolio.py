'''Portfolio: does a strategy help a book I have? And the books themselves.'''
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
KEY, SAVE = f'value_{ds.name}', f'save_{ds.name}'
src = book.sources(ds)
help_tab, books_tab, build_tab = st.tabs(['Does it help my book?', 'My books', 'Build a book'])
NOT_RESEARCH = ('cheat', 'placebo', '_dev', '_test')


def short(s):
    return src.get(s, s).split('__')[0]


with help_tab:
    base = [s for s in src if not (s.startswith('run:') and any(w in s for w in NOT_RESEARCH))]
    cands = [s for s in base if s.startswith('eval:')]
    if not cands:
        st.info('First evaluate a strategy in **Design**. Then you can test it against a book here.')
    elif len(base) < 2:
        st.info('You need a book to compare with: evaluate a second strategy, or build a book.')
    else:
        if st.session_state.get('go_cand') in cands:
            st.session_state['cand_pick'] = st.session_state.pop('go_cand')
        a, b, c, d = st.columns([3, 3, 2, 1], vertical_alignment='bottom')
        cand = a.selectbox('Candidate', cands, format_func=lambda s: src[s], key='cand_pick', help='The strategy you want to add')
        others = [s for s in base if s != cand]
        first = next((i for i, s in enumerate(others) if s.startswith('book:')), next((i for i, s in enumerate(others) if s.startswith('run:')), 0))
        ref = b.selectbox('Book you have', others, index=first, format_func=lambda s: src[s], help='A saved book, one strategy, or a pipeline run')
        share = c.select_slider('Share of the risk for the candidate', ['automatic'] + [f'{int(100 * x)}%' for x in book.SHARES[1:-1]], value='automatic',
                                help='automatic = half of the share that was best in the past. The best one is always too optimistic.')
        if d.button('Compare', type='primary', width='stretch', disabled=ui.job_running(KEY)):
            ui.job_start(KEY, ['addvalue', '--book', ref, '--cand', cand] + ([] if share == 'automatic' else ['--share', str(float(share[:-1]) / 100)]), ds.name)
            st.rerun()
        state = ui.job_view(KEY, 'Backtesting the book with 0% to 100% of the candidate')
        r = read_json(ds.lab / 'added_value' / f'{ref}__{cand}.json'.replace(':', '-'))
        if r is None and state != 'running':
            st.markdown('A weak strategy that earns **at other times** can be worth more than a strong one that repeats the book. Press **Compare**.')
        if r and state != 'running':
            v = book.verdict(r)
            A, M, K = (r['reports'][k]['metrics'] for k in ('book', 'mix', 'candidate'))
            st.markdown(f'## {ui.score_line(v)}')
            ui.pills(f'{fmt(r["share"], "pct")} of the risk to the candidate', f'{r["start"]} → {r["end"]}, before the holdout', f'computed {r["when"][:16].replace("T", " ")}')
            a, b = st.columns([1, 1], gap='large')
            with a:
                ui.checks(v)
            with b:
                t = pd.DataFrame({'': ['Sharpe', 'Return / yr', 'Volatility', 'Max drawdown', 'Cost / yr', 'Turnover / yr'],
                                  'book': [fmt(A['sharpe']), fmt(A['ann_return'], 'pct'), fmt(A['ann_vol'], 'pct'), fmt(A['max_drawdown'], 'pct'), fmt(A['cost_ann'], 'pct'), fmt(A['annual_turnover']) + '×'],
                                  'candidate': [fmt(K['sharpe']), fmt(K['ann_return'], 'pct'), fmt(K['ann_vol'], 'pct'), fmt(K['max_drawdown'], 'pct'), fmt(K['cost_ann'], 'pct'), fmt(K['annual_turnover']) + '×'],
                                  'together': [fmt(M['sharpe']), fmt(M['ann_return'], 'pct'), fmt(M['ann_vol'], 'pct'), fmt(M['max_drawdown'], 'pct'), fmt(M['cost_ann'], 'pct'), fmt(M['annual_turnover']) + '×']})
                st.dataframe(t, hide_index=True, width='stretch')
                ui.caption('Same dates and same cost model for the three. "Together" is a new backtest of the added positions, not an average of returns.')
                nm = st.text_input('Save "together" as a book', placeholder='core', key='save_name')
                if st.button('Save the book', disabled=not nm or ui.job_running(SAVE)):
                    ui.job_start(SAVE, ['savebook', nm, '--part', f'{ref}={1 - r["share"]}', '--part', f'{cand}={r["share"]}'], ds.name)
                    st.rerun()
                if ui.job_view(SAVE, 'Saving the book') == 'done':
                    st.success(f'Book "{ui.job_answer(SAVE)["name"]}" saved. See the tab **My books**.')

            x = pd.to_datetime(r['returns']['date'])
            R = pd.DataFrame({k: r['returns'][k] for k in ('book', 'candidate', 'mix')}, index=x)
            a, b = st.columns(2)
            with a:
                f = ui.fig(320, y='.0%')
                for k, nm_, co in (('book', 'book alone', 'orange'), ('candidate', 'candidate alone', 'aqua'), ('mix', 'together', 'blue')):
                    ui.line(f, x, (1 + R[k]).cumprod() - 1, nm_, co, 2.4 if k == 'mix' else 1.6)
                ui.chart('Growth, after costs', f, 'The three books have the same target volatility.')
            with b:
                t = r['curve']
                f = ui.fig(320, hover='closest', xt='share of the risk given to the candidate')
                ui.line(f, [f'{d_["share"]:.0%}' for d_ in t], [d_['sharpe'] for d_ in t], 'Sharpe', mode='lines+markers', marker=dict(size=8), hovertemplate='%{x}: Sharpe %{y:.2f}<extra></extra>')
                f.add_hline(y=t[0]['sharpe'], line=dict(color=P['orange'], width=1.5, dash='dot'), annotation_text='book alone', annotation_position='bottom right')
                ui.chart('How much of it?', f, f'Sharpe after costs for each share. Best in the past: {fmt(r["best_share"], "pct")}. Used here: {fmt(r["share"], "pct")}.',
                         'A round hill: the exact share does not matter much. If the top is at 5%, the candidate is a detail. If it is at 0%, it does not help. We take half of the best share, because the top of this curve was chosen with the answer in hand.')
            a, b = st.columns(2)
            with a:
                g = r['gain']
                f = ui.fig(290, hover='closest', xt='change of the Sharpe')
                f.add_bar(x=g['draws']['x'], y=g['draws']['n'], marker_color=[P['blue'] if u > 0 else P['orange'] for u in g['draws']['x']])
                f.update_layout(bargap=0.04, barcornerradius=0)
                f.add_vline(x=g['value'], line=dict(color=P['text'], width=1.5, dash='dot'), annotation_text='measured')
                ui.chart('Is the gain real?', f, f'Gain {fmt(g["value"], "snum")}, 95% range {fmt(g["lo"], "snum")} to {fmt(g["hi"], "snum")}. 1000 histories, the same days for both books.',
                         'Both books are measured on the same resampled days, so what they have in common cancels. That is why this range is much narrower than the range of one Sharpe. The p-value is multiplied by the number of candidates you tried on this book.')
            with b:
                f = ui.fig(290)
                ui.line(f, r['corr']['roll']['date'], r['corr']['roll']['y'], 'correlation, 126 days')
                f.update_yaxes(range=[-1, 1])
                ui.chart('Is it a different bet?', ui.zero(f), f'Correlation with the book: {fmt(r["corr"]["daily"])} daily, {fmt(r["corr"]["weekly"])} weekly, {fmt(r["corr"]["positions"])} between the positions.',
                         f'Simple rule: the candidate helps if its Sharpe is above *correlation × Sharpe of the book*. Here {fmt(K["sharpe"])} against {fmt(r["needed"])}. A correlation that jumps up in bad times means that the diversification leaves when you need it.')
            a, b = st.columns(2)
            with a:
                f = ui.fig(290, y='.0%')
                ui.line(f, x, report.drawdown(R['book']), 'book alone', 'orange', 1.6)
                ui.line(f, x, report.drawdown(R['mix']), 'together', 'blue', 2.0)
                ui.chart('Drawdowns, before and after', f, f'On the worst 10% of the days of the book, the book makes {fmt(r["bad_days"]["book"], "pct")} and the candidate {fmt(r["bad_days"]["cand"], "pct")} on average.',
                         'The best candidate earns something, or at least loses less, on the bad days of the book.')
            with b:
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

with books_tab:
    bs = {b['name']: b for b in book.books(ds)}
    if not bs:
        st.info('No book saved yet. Save one from the comparison, or in **Build a book**.')
    else:
        name = st.selectbox('Book', list(bs))
        B = bs[name]
        rep = B['report']
        r = pd.read_parquet(ds.lab / 'books' / name / 'returns.parquet')
        r['date'] = pd.to_datetime(r['date'])
        r = r.set_index('date')
        r['net'] = (1 + r['gross_ret']) * (1 - r['cost']) - 1
        report.headline(rep)
        mm = rep.get('members')
        a, b = st.columns([1, 1])
        with a:
            st.markdown('### Members')
            st.dataframe(pd.DataFrame([{'member': src.get(k, k), 'share of risk': 100 * s, 'Sharpe alone': (mm['sharpe'][mm['names'].index(k)] if mm else rep['metrics']['sharpe'])} for k, s in B['members'].items()]),
                         hide_index=True, width='stretch', column_config={'share of risk': st.column_config.NumberColumn(format='%.0f %%'), 'Sharpe alone': st.column_config.NumberColumn(format='%.2f')})
            with st.expander(f'History ({len(B["history"])} versions)'):
                for h in reversed(B['history']):
                    st.markdown(f'**{h["when"][:16].replace("T", " ")}** · ' + ' + '.join(f'{s:.0%} {short(k)}' for k, s in h['members'].items()))
        with b:
            if mm:
                c = np.array(mm['corr'])
                lab = [k.split(':')[1].split('__')[0] for k in mm['names']]
                f = ui.fig(120 + 45 * len(lab), hover='closest')
                f.add_heatmap(z=c, x=lab, y=lab, zmin=-1, zmax=1, colorscale=ui.diverging(), text=np.round(c, 2), texttemplate='%{text}', showscale=False)
                f.update_yaxes(autorange='reversed')
                ui.chart('Correlation of the members', f, 'Daily returns, after costs. Near 0 = good company.')
        t = st.tabs(['Growth', 'Risk and factors', 'Costs and size', 'Holdout'])
        with t[0]:
            report.growth(r, 'b')
            a, b = st.columns(2)
            with a:
                report.luck_sharpe(rep, 'b')
            with b:
                report.regimes(rep, 'b')
            report.months(rep, 'b')
        with t[1]:
            a, b = st.columns(2)
            with a:
                report.factors(rep, 'b')
            with b:
                report.under_water(r['net'], rep, 'b')
        with t[2]:
            report.costs(rep, 'b')
        with t[3]:
            report.holdout(ds, 'book', name, rep, r['net'])

with build_tab:
    ui.caption('Choose the members and their share of the risk. Each member is first scaled to the same volatility, so 50 / 50 means equal risk, not equal money.')
    pick = st.multiselect('Members', list(src), format_func=lambda s: src[s], key='build_pick')
    if pick:
        t = st.data_editor(pd.DataFrame({'member': [src[s] for s in pick], 'share': [round(100 / len(pick), 1)] * len(pick)}), hide_index=True, disabled=['member'], width='stretch', key='build_' + '_'.join(pick),
                           column_config={'share': st.column_config.NumberColumn('share of risk, %', min_value=0.0, max_value=100.0, step=1.0)})
        ui.caption('The shares are scaled to add up to 100%. Equal shares are hard to beat: a clever weight learned from a few years is mostly noise.')
        a, b = st.columns([2, 1], vertical_alignment='bottom')
        nm = a.text_input('Name', placeholder='core', key='build_name', help='An existing name makes a new version. The old one stays in the history.')
        if b.button('Build', type='primary', width='stretch', disabled=not nm or ui.job_running(SAVE) or t['share'].sum() <= 0):
            ui.job_start(SAVE, ['savebook', nm] + [x for s, w in zip(pick, t['share']) if w > 0 for x in ('--part', f'{s}={w / 100}')], ds.name)
            st.rerun()
        if ui.job_view(SAVE, 'Building the book') == 'done':
            st.success(f'Book "{ui.job_answer(SAVE)["name"]}" saved. See the tab **My books**.')

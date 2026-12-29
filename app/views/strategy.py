'''Strategy report: everything about ONE evaluated strategy, alone. No book here.'''
import numpy as np
import pandas as pd
import report
import streamlit as st
import ui
from ui import P, fmt

from src.lab import evaluate

ds, n, pages = st.session_state['ds'], st.session_state['count'], st.session_state['pages']
rows = {r['id']: r for r in evaluate.evaluations(ds.lab)}
if not rows:
    st.info('Nothing evaluated on this dataset yet. Write a strategy in **Design** and press **Evaluate**.')
    st.page_link(pages['design'], label='Open Design')
    st.stop()
ids = list(rows)
want = st.session_state.pop('eval_id', None)
if want in ids:
    st.session_state['strategy_pick'] = want
elif st.session_state.get('strategy_pick') not in ids:
    st.session_state['strategy_pick'] = ids[0]


def label(i):
    r = rows[i]
    diff = [f'{k} {v:g}' if isinstance(v, float) else f'{k} {v}' for k, v in r['settings'].items() if v != evaluate.SETTINGS[k]]
    return f'{r["name"]}  ·  {r["when"][:16].replace("T", " ")}  ·  version {r["code_hash"][:6]}' + (f'  ·  {", ".join(diff)}' if diff else '')


eid = st.selectbox('Evaluated strategy', ids, format_func=label, key='strategy_pick')
res = rows[eid]
folder = ds.lab / 'evaluations' / eid
q, pnl = res['predictive'], res['pnl']
r = pd.read_parquet(folder / 'returns.parquet')
r['date'] = pd.to_datetime(r['date'])
r = r.set_index('date')
r['net'] = (1 + r['gross_ret']) * (1 - r['cost']) - 1
v = evaluate.verdict(res, n['trials'])
trials = n['trials']

st.markdown(f'*{ui.esc(res["intuition"])}*  \n<span class="caption">{ui.esc(res["reference"])}</span>', unsafe_allow_html=True)
ui.track('strategy', (4,))
ui.pills('ML model' if res['kind'] == 'model' else 'rule', res['family'].replace('_', ' '), f'search period {r.index[0].date()} → {r.index[-1].date()}',
         f'{fmt(res["settings"]["aum"], "usd")} managed')

names = ['Verdict', 'Does it predict?', 'Does it earn?', 'Risk and factors', 'Costs and size'] + (['Inside the model'] if res.get('model') else []) + ['Holdout', 'Code']
report.why_low_vol(pnl, res['settings'], folder / 'weights.parquet')
tabs = dict(zip(names, st.tabs(names)))

with tabs['Verdict']:
    a, b = st.columns([1, 1], gap='large')
    with a:
        st.markdown(f'### {ui.score_line(v)}')
        ui.checks(v)
        ui.caption('✕ on "It is not luck" or "It earns after costs" = stop, or go back to the idea. ! = know why before you go on. '
                   'The number of trials is the one of today.')
        failed = any(x[0] == 'fail' for x in v)
        if st.button('Try it in a book anyway' if failed else 'Keep it: does it help a book?', type='secondary' if failed else 'primary',
                     help='Goes to the book pages. The strategy itself does not change any more.'):
            st.session_state['go_cand'] = f'eval:{eid}'
            st.switch_page(pages['addvalue'])
    with b:
        report.growth(r, 'v')
    report.headline(pnl)

with tabs['Does it predict?']:
    p_all, dsr_ic = evaluate.adjusted_p(q['p_rw'], q['k'], trials), evaluate.deflated(q['dsr_ic'], trials)
    k = st.columns(6)
    k[0].metric('Mean IC', fmt(q['mean_ic'], 'ic'), help='Average rank correlation between the score and the return of the next 20 days, date by date. 0.02 is useful, 0.05 is a lot.')
    k[1].metric('t, block bootstrap', fmt(q['t']), help=f'Mean IC / its error. The error uses blocks of about {q["block"]:.0f} days, because the 20-day labels overlap.')
    k[2].metric('p, this test alone', fmt(q['p_single'], 'p'), help='Chance to see such a t by luck, for one test')
    k[3].metric('p, Romano-Wolf', fmt(q['p_rw'], 'p'), help=f'The same for the best of the {q["k"]} version(s) of this evaluation')
    k[4].metric('p, all trials', fmt(p_all, 'p'), help=f'Romano-Wolf p × {trials} trials / {q["k"]}. This one decides: below 0.05.')
    k[5].metric('Deflated Sharpe of the IC', fmt(dsr_ic, 'pct'), help='Chance that the IC beats the best of all the lucky trials. Uses one date in 20, so it is strict.')
    g = ui.grid(9, 'predict')
    with next(g):
        f = ui.fig(290, hover='closest', xt='t-stat')
        f.add_bar(x=q['luck']['x'], y=q['luck']['n'], marker_color=P['orange'], name='luck alone (1000 draws)', hovertemplate='t %{x:.1f}<extra></extra>')
        f.update_layout(bargap=0.04, barcornerradius=0)
        f.add_vline(x=q['t'], line=dict(color=P['blue'], width=2.5), annotation_text='your strategy', annotation_font_color=P['text'])
        ui.chart('Is it luck?', f, 'Orange: the t-stats that a useless signal gets, on blocks of the same days. Blue line: yours.',
                 'We take your daily ICs, remove their average (so the true effect is zero), and draw 1000 new histories from blocks of days. The further the blue line is to the right of the hill, the less luck can explain it. '
                 'The best of many tries needs to be further right: that is what Romano-Wolf and "all trials" add.')
    with next(g):
        t = q['decay']
        f = ui.fig(290, y='.3f', xt='days ahead', hover='closest')
        ui.line(f, [str(d['h']) for d in t], [d['ic'] for d in t], 'mean IC', mode='lines+markers', marker=dict(size=9),
                error_y=dict(type='data', array=[1.96 * d['se'] for d in t], color=P['sub'], thickness=1.2, width=4), hovertemplate='%{x} days: IC %{y:.3f}<extra></extra>')
        ui.chart('How far ahead does it see?', ui.zero(f), 'Mean IC for returns over 1 to 60 days, with the 95% range.', 'IC that grows with the horizon: a slow effect, cheap to trade. IC only at 1 day: fast and expensive.')
    with next(g):
        f = ui.fig(290, y='.0%', hover='closest', xt='group of stocks, from worst to best score')
        f.add_bar(x=[str(i + 1) for i in range(len(q['deciles']))], y=q['deciles'], marker_color=[P['blue'] if x > 0 else P['orange'] for x in q['deciles']], hovertemplate='group %{x}: %{y:.1%} a year<extra></extra>')
        ui.chart('From the worst to the best stocks', ui.zero(f), 'Return of 10 equal groups against the average stock, per year, before costs.',
                 'You want stairs that go up. If only group 10 or only group 1 works, the effect sits in few stocks (and maybe in stocks that you cannot short).')
    with next(g):
        t = q['years']
        f = ui.fig(290, y='.3f', hover='closest')
        f.add_bar(x=[str(d['year']) for d in t], y=[d['ic'] for d in t], marker_color=[P['blue'] if (d['ic'] or 0) > 0 else P['orange'] for d in t], hovertemplate='%{x}: IC %{y:.3f}<extra></extra>')
        ui.chart('Year by year', ui.zero(f), 'Mean IC of each year.', 'A real effect is there in most years. If it fades in the last years, others found it too.')
    with next(g):
        t = q['delay']
        f = ui.fig(290, hover='closest', xt='extra days before you trade')
        ui.line(f, [str(d['lag']) for d in t], [d['sharpe'] for d in t], 'Sharpe', mode='lines+markers', marker=dict(size=9), customdata=[d['ret_ann'] for d in t],
                hovertemplate='%{x} days late: Sharpe %{y:.2f}, return %{customdata:.1%}<extra></extra>')
        ui.chart('What if you trade late?', ui.zero(f), 'The simplest book (all stocks, weight = score, no cost), traded k days after the signal.',
                 'A slow fall is good: you can trade slowly. A cliff after one day means that the profit is a very fast effect, or an error in the prices (a wrong close that is corrected the next day).')
    with next(g):
        grp = q['groups']
        f = ui.fig(290, y='.3f', hover='closest')
        f.add_bar(x=['low', 'middle', 'high'], y=grp['liquidity'], name='by liquidity', marker_color=P['blue'], hovertemplate='%{x} liquidity: IC %{y:.3f}<extra></extra>')
        f.add_bar(x=['low', 'middle', 'high'], y=grp['volatility'], name='by volatility', marker_color=P['orange'], hovertemplate='%{x} volatility: IC %{y:.3f}<extra></extra>')
        ui.chart('In which stocks does it work?', ui.zero(f), 'Mean IC inside three groups of stocks.', 'If it works only in the low-liquidity group, the paper profit is hard to collect: these stocks are expensive to trade.')
    if q['variants']:
        t = q['variants']
        with next(g):
            f = ui.fig(60 + 34 * len(t), x='.3f', hover='closest')
            f.add_scatter(x=[d['ic'] for d in t], y=[d['name'] for d in t], mode='markers', marker=dict(size=11, color=[P['blue']] + [P['orange']] * (len(t) - 1)),
                          error_x=dict(type='data', array=[1.96 * d['se'] for d in t], color=P['sub'], thickness=1.2, width=4), hovertemplate='%{y}: IC %{x:.3f}<extra></extra>')
            f.update_yaxes(autorange='reversed')
            ui.chart('Plateau or spike?', ui.zero(f, 0), 'Mean IC of every setting of the GRID. Blue = as written.', 'A real effect changes slowly with its parameter: the dots stay together. One good dot between bad ones is luck. Do not move to the best dot: that is choosing with the answer.')
        with next(g):
            if 'pbo' in q:
                lg = np.array(q['pbo']['logits'])
                c, e = np.histogram(lg, bins=20)
                x = (e[1:] + e[:-1]) / 2
                f = ui.fig(60 + 34 * max(len(t), 6), hover='closest', xt='rank of the winner in the other half (left of 0 = below the median)')
                f.add_bar(x=x, y=c, marker_color=[P['blue'] if u > 0 else P['orange'] for u in x])
                f.update_layout(bargap=0.04, barcornerradius=0)
                ui.chart('Probability of backtest overfitting', ui.zero(f, 0), f'PBO = {fmt(q["pbo"]["pbo"], "pct")}: how often the best setting of one half is below the median in the other half.',
                         'We cut the history in 10 pieces, take 5 to choose the best setting and 5 to check it, in all 252 ways (Bailey and Lopez de Prado). Near 0%: the best stays good. Near 50%: the choice means nothing. '
                         'With settings that are almost the same, the ranks are noise and PBO is near 50% without harm: look at the dots on the left first.')
    ac = q['autocorr']
    ui.caption(f'How fast the score changes: rank correlation with itself 1 day ago {fmt(ac["1"])}, 5 days {fmt(ac["5"])}, 20 days {fmt(ac["20"])}, 60 days {fmt(ac["60"])}. Low = many trades.')

with tabs['Does it earn?']:
    g = ui.grid(6, 'earn')
    with next(g):
        report.growth(r, 'e')
    with next(g):
        report.luck_sharpe(pnl, 'e')
    with next(g):
        t = pnl['years']
        f = ui.fig(260, y='.0%', hover='closest')
        f.add_bar(x=[str(d['year']) for d in t], y=[d['ret'] for d in t], marker_color=[P['blue'] if d['ret'] > 0 else P['orange'] for d in t], customdata=[d['sharpe'] for d in t],
                  hovertemplate='%{x}: %{y:.1%}, Sharpe %{customdata:.2f}<extra></extra>')
        ui.chart('Year by year', ui.zero(f), 'Net return of each year (the first and last year may be short).', 'Most years should be positive. One great year is not a strategy.')
    with next(g):
        report.months(pnl, 'e')
    with next(g):
        f = ui.fig(280, y='.0%')
        ui.line(f, r.index, r['long_ret'].cumsum(), 'stocks bought')
        ui.line(f, r.index, r['short_ret'].cumsum(), 'stocks sold short', 'orange')
        ui.chart('Long side and short side', f, 'Sum of the daily contributions, before costs.', 'The market moves both lines in opposite directions: look at their sum. If the profit comes only from the short side, borrow fees and squeezes are your main risk.')
    with next(g):
        roll = r['net'].rolling(252)
        f = ui.fig(280)
        ui.line(f, r.index, roll.mean() / roll.std() * np.sqrt(252), 'Sharpe of the last 252 days')
        ui.chart('Rolling Sharpe', ui.zero(f), 'Sharpe of the last year, day by day.', 'One year is very noisy: a true Sharpe of 1 is below zero in about 1 year of 6. Look for a trend, not for the level.')

with tabs['Risk and factors']:
    g = ui.grid(5, 'risk')
    with next(g):
        report.factors(pnl, 'r')
    with next(g):
        report.regimes(pnl, 'r')
    with next(g):
        report.under_water(r['net'], pnl, 'r')
    with next(g):
        t = res['similar']
        if t:
            f = ui.fig(260, hover='closest')
            f.add_bar(y=[x for x, _ in t], x=[y for _, y in t], orientation='h', marker_color=P['blue'], hovertemplate='%{y}: %{x:+.2f}<extra></extra>')
            f.update_yaxes(autorange='reversed')
            f.update_xaxes(range=[-1, 1])
            ui.chart('Closest features', f, 'Rank correlation of the raw value with the features you already have.', 'Near ±1: it is that feature with another name.')
    with next(g):
        tl, bk = pnl['tail'], pnl['book']
        st.markdown('### The shape of the days')
        st.dataframe(pd.DataFrame([('Worst day', fmt(tl['worst_day'], 'pct')), ('Best day', fmt(tl['best_day'], 'pct')), ('Loss of a 1-in-20 day (VaR 95%)', fmt(tl['var95'], 'pct')),
                                   ('Average of these days (ES 95%)', fmt(tl['es95'], 'pct')), ('Skewness (below 0: big losses, small gains)', fmt(tl['skew'])),
                                   ('Kurtosis (normal = 3)', fmt(tl['kurt'])), ('Market beta', fmt(pnl['metrics']['market_beta'])),
                                   ('Gross exposure (target book)', f'{fmt(bk["gross"])}×'), ('Largest single weight', fmt(bk['max_weight'], 'pct')), ('Stocks in the book', f'{bk["names"]:.0f}'),
                                   ('Leverage cap reached', f'{fmt(bk["capped"], "pct")} of the weeks'), ('Styles removed from the book', ', '.join(bk['removed']).replace('_', ' ') or 'none')],
                                  columns=['', 'value']), hide_index=True, width='stretch', height=460)

with tabs['Costs and size']:
    report.costs(pnl, 'c')

if res.get('model'):
    with tabs['Inside the model']:
        M = res['model']
        yrs = [y for y in M['years'] if not y.get('locked')]
        vs = M['versus_linear']
        k = st.columns(4)
        k[0].metric('IC of the model', fmt(vs['ic'], 'ic'))
        k[1].metric('IC of a linear regression', fmt(vs['ic_linear'], 'ic'), help='Same features, same dates, same refits')
        k[2].metric('Gain of the model', fmt(vs['gain'], 'ic'), help=f'p = {fmt(vs["p"], "p")} (block bootstrap of the daily difference)')
        k[3].metric('IC on its own training data', fmt(float(np.mean([y['ic_train'] for y in yrs])), 'ic'), help='Much higher than the real IC = the model learned noise')
        st.markdown('**The model earns its complexity.**' if vs['p'] < 0.05 else '**The straight line is as good.** Use the linear model, or give this one something to find: features that depend on each other.')
        a, b = st.columns(2)
        with a:
            f = ui.fig(300, y='.3f', hover='x unified')
            x = [str(y['year']) for y in yrs]
            for nm, kk, co in (('on training data', 'ic_train', 'orange'), ('model, new year', 'ic', 'blue'), ('linear, new year', 'ic_linear', 'aqua')):
                ui.line(f, x, [y[kk] for y in yrs], nm, co, mode='lines+markers', marker=dict(size=8))
            ui.chart('Training against reality', ui.zero(f), 'IC on the years used for the fit, and on the next year that the model never saw.', 'A big gap between orange and blue = overfitting. Make the model simpler (smaller depth, more shrinkage) or use fewer features.')
        with b:
            t = M['importance']
            f = ui.fig(max(260, 70 + 30 * len(t)), x='.3f', hover='closest', xt='IC lost')
            f.add_bar(y=[d['feature'] for d in t], x=[d['ic_lost'] for d in t], orientation='h', marker_color=P['blue'], hovertemplate='%{y}: %{x:.4f}<extra></extra>')
            f.update_yaxes(autorange='reversed')
            ui.chart('Which features matter?', ui.zero(f, 0), 'IC that is lost when one feature is shuffled between the stocks of the same day. Only years that the model did not see.', 'Zero or below: the model does not need this feature. Two features that say the same thing share the importance, so both look small.')
        shp = M['shape']
        st.markdown('### What does the model believe?')
        cols = st.columns(4)
        for i, (nm, y) in enumerate(shp['y'].items()):
            with cols[i % 4]:
                f = ui.fig(190, hover='closest')
                ui.line(f, shp['x'], y, nm, 'blue')
                lim = max(max(abs(u) for u in w) for w in shp['y'].values()) * 1.15 or 1
                f.update_yaxes(range=[-lim, lim], showticklabels=False)
                f.update_layout(title=dict(text=nm, font=dict(size=13), x=0.02))
                st.plotly_chart(ui.zero(f), width='stretch', config={'displayModeBar': False}, key=f'shape_{nm}')
        ui.caption('Left = lowest stock of the day for this feature, right = highest. Up = the model expects a better return. All charts have the same scale.')
        with st.expander('How to read it'):
            st.markdown('We move one feature from the lowest to the highest rank, keep the others, and look at the average prediction (partial dependence). A straight line: the linear model can do it too. A step or a U: this is what the extra complexity buys. **Compare the direction with your intuition**: if it is the opposite, ask why before you trade it.')
        if 'pair' in M:
            t = M['pair']
            f = ui.fig(340, hover='closest', xt=t['a'], yt=t['b'])
            z = np.array(t['z'])
            top = np.abs(z).max() or 1
            f.add_heatmap(z=z, x=t['x'], y=t['x'], zmin=-top, zmax=top, colorscale=ui.diverging(), showscale=False, hovertemplate=t['a'] + ' %{x:.1f}, ' + t['b'] + ' %{y:.1f}: %{z:.3f}<extra></extra>')
            a, b = st.columns([3, 2])
            with a:
                ui.chart('Do the two main features work together?', f, 'Prediction when both move. Blue = the model likes it, orange = it does not.', 'If each row is only a lighter copy of the others, the effects simply add up. If the pattern turns or appears only in one corner, there is an interaction.')
            with b:
                st.markdown('### Each refit')
                st.dataframe(pd.DataFrame([{'year': str(y['year']), 'data until': y['train_end'], 'estimator': y['chosen'] + 1, 'IC': fmt(y.get('ic'), 'ic') if not y.get('locked') else 'locked'} for y in M['years']]), hide_index=True, width='stretch')
                for i, e in enumerate(M['estimators']):
                    ui.caption(f'Estimator {i + 1}: <code>{ui.esc(" ".join(e.split())[:200])}</code>')

with tabs['Holdout']:
    report.holdout(ds, 'eval', eid, pnl, r['net'])
with tabs['Code']:
    ui.caption(f'The exact code of this evaluation. It is stored with the result, so an old number can always be explained. Transform: <b>{res["transform"]}</b>.')
    st.code((folder / 'code.py').read_text(), language='python')

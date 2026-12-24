'''Pipeline runs: the folders runs/{run_id}/ written by the scripts 04 to 09. This page only reads them.'''
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from ui import P, fmt

from src.dashboard import data

BLUE, ORANGE, GREEN, RED, GREY = P['blue'], P['orange'], P['blue'], P['orange'], P['sub']      # gain = blue, loss = orange
SERIES = [P[c] for c in ui.SERIES]
diverging = ui.diverging


def style(fig, height=320, pct_y=False, yfmt='.0%'):
    fig.update_layout(ui.fig(height).layout)
    fig.update_yaxes(tickformat=yfmt if pct_y else None)
    return fig


def chart(fig, caption, why=''):
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    ui.caption(caption)
    if why:
        with st.expander('How to read it'):
            st.markdown(why)


PERIOD_WORD = {'pre_holdout': 'search', 'holdout': 'holdout', 'full': 'full'}

# ----------------------------------------------------------------------------- cached loaders
runs_table = st.cache_data(data.runs_table)
returns = st.cache_data(data.returns)

# ----------------------------------------------------------------------------- header
ds, count = st.session_state['ds'], st.session_state['count']
if not ds.runs.exists():
    st.info('No pipeline run on this dataset yet.')
    st.stop()
period_label = st.segmented_control('Period', list(data.PERIODS), default='Search')
period = data.PERIODS[period_label or 'Search']
runs_dir, n_looks = ds.runs, count['looks']
if period == 'holdout':
    st.info(f'You are looking at the holdout. It has been looked at {n_looks} times on this dataset, and the Sharpe range '
            'is widened for every look. Compare ideas on the search period; open the holdout only to confirm one.')

table = runs_table(runs_dir, period)
with_bt = table.loc[table['period'] != '—', 'run'].tolist()
if 'run' not in st.session_state or st.session_state.run not in with_bt:
    st.session_state.run = with_bt[0] if with_bt else None

tab_runs, tab_run, tab_pf, tab_cmp, tab_sig = st.tabs(['Runs', 'Run detail', 'How the book is built', 'Compare', 'Signals'])

# ----------------------------------------------------------------------------- Runs
with tab_runs:
    c1, c2 = st.columns([4, 1], vertical_alignment='center')
    show_all = c2.toggle('Show all runs', value=False, help='Also show dev drafts and cheat / placebo benchmarks')
    if c2.button('Reload runs'):
        st.cache_data.clear()
        st.rerun()
    shown = table if show_all else table[table['kind'].isin(['research', 'walk-forward'])]
    c1.markdown(f'### {len(shown)} runs')
    cols = ['run', 'kind', 'period', 'Sharpe', 'low', 'high', 'Sortino', 'return/yr', 'max DD', 'cost/yr',
            'Sharpe 2× cost', 'alpha t', 'factor alpha t', 'years', 'last stage']
    view = shown[cols].copy()
    view['period'] = view['period'].map(PERIOD_WORD).fillna(view['period'])
    view[['return/yr', 'max DD', 'cost/yr']] *= 100        # shown as 11.6 %, one decimal for every row
    pct, two = st.column_config.NumberColumn(format='%.1f %%'), st.column_config.NumberColumn(format='%.2f')
    event = st.dataframe(
        view, hide_index=True, width='stretch', height=36 * (len(view) + 1) + 4, on_select='rerun', selection_mode='single-row', key='runs_df',
        column_config={'Sharpe': two, 'Sortino': two, 'Sharpe 2× cost': two, 'alpha t': st.column_config.NumberColumn('α t mkt', format='%.2f'),
                       'factor alpha t': st.column_config.NumberColumn('α t factors', format='%.2f'),
                       'years': st.column_config.NumberColumn(format='%.1f'),
                       'return/yr': pct, 'max DD': pct, 'cost/yr': pct,
                       'low': st.column_config.NumberColumn('95% low', format='%.2f'),
                       'high': st.column_config.NumberColumn('95% high', format='%.2f')})
    st.markdown('<div class="caption">Net of trading costs. Click a row, then open <b>Run detail</b>. '
                'Walk-forward runs always show their full history: every year they report is out-of-sample.</div>',
                unsafe_allow_html=True)
    if event.selection.rows:
        picked = shown.iloc[event.selection.rows[0]]['run']
        if picked in with_bt:
            st.session_state.run = picked
    with st.expander('How to read this table'):
        st.markdown('''
- **Sharpe**: return per unit of risk, per year, **after costs**. Above 1 is good for a real book; synthetic markets give higher numbers on purpose.
- **95% low / high**: the range of the Sharpe from a bootstrap. If *low* is near 0, the result may be luck. In the holdout, the range is widened for every look.
- **Sortino**: like the Sharpe, but only losses count as risk. Much higher than the Sharpe = gains bigger than losses.
- **max DD**: the worst fall from a peak. **cost/yr**: what trading costs per year.
- **Sharpe 2× cost**: the Sharpe if costs were twice as high. If it collapses, the strategy depends on cheap trading.
- **α t mkt**: the t-stat of the return left after the market. **α t factors**: left after the market AND known factors (momentum, low volatility, illiquidity...). Above 2 = probably something new, not a cheap factor in disguise.
- **period**: *pre_holdout* = the search period (where ideas are compared), *holdout* = the untouched last 3 years.
''')

# ----------------------------------------------------------------------------- Run detail
with tab_run:
    if not with_bt:
        st.write('No run with a backtest on this dataset yet.')
    else:
        run_name = st.selectbox('Run', with_bt, key='run')          # also the run of the Portfolio tab
        run = runs_dir / run_name
        row = table.set_index('run').loc[run_name]
        used = row['period']
        m = data.metrics(run, period)
        st.markdown(f'### {run_name}<span class="pill">{row["kind"]}</span><span class="pill">{PERIOD_WORD.get(used, used)} period</span>'
                    f'<span class="pill">{m.get("start", "")} → {m.get("end", "")}</span>', unsafe_allow_html=True)
        sc = data.signals_config(run)
        for s in sc.get('strategies') or []:
            st.info(f'**Idea: {s["name"]}**, family *{s["family"]}*, {"higher = buy" if s["sign"] > 0 else "higher = sell"}'
                    f'{" (with the base signals)" if sc.get("with_base") else " (alone)"}.  \n{s["intuition"]}  \n'
                    f'*{s["reference"]}* · code {s["code_hash"]}')

        k = st.columns(4) + st.columns(4)
        k[0].metric('Sharpe, net', fmt(row['Sharpe']), help=f'95% range {fmt(row["low"])} to {fmt(row["high"])}')
        k[1].metric('Sortino', fmt(row['Sortino']), help='Like the Sharpe, but only losing days count as risk')
        k[2].metric('Return per year', fmt(row['return/yr'], 'pct'))
        k[3].metric('Max drawdown', fmt(row['max DD'], 'pct'))
        k[4].metric('Cost per year', fmt(row['cost/yr'], 'pct'))
        k[5].metric('Sharpe at 2× costs', fmt(row['Sharpe 2× cost']))
        k[6].metric('Alpha t, after market', fmt(row['alpha t']), help='Newey-West t-stat of the return left after the market')
        k[7].metric('Alpha t, after factors', fmt(row['factor alpha t']),
                    help='Left after market + known factors (momentum, low vol, ...). The honest test of "new".')

        r = returns(run, used)
        wealth_net, wealth_gross = (1 + r['net_ret']).cumprod(), (1 + r['gross_ret']).cumprod()
        fig = go.Figure()
        fig.add_scatter(x=r.index, y=wealth_gross - 1, name='before costs', line=dict(color=GREY, width=1.5, dash='dot'))
        fig.add_scatter(x=r.index, y=wealth_net - 1, name='after costs', line=dict(color=BLUE, width=2.2))
        h = data.metrics(run, 'holdout')
        if used == 'full' and h.get('start') and row['kind'] != 'walk-forward':
            fig.add_vrect(x0=h['start'], x1=h['end'], fillcolor=P['card'], line_width=0, layer='below',
                          annotation_text='holdout', annotation_position='top left')
        st.markdown('### Growth of the book')
        chart(style(fig, 380, pct_y=True), 'Cumulative return, compounded daily. The gap between the two lines is what trading costs you.',
              'The book is long-short and dollar-neutral, so its return is the spread between the stocks it buys and sells. '
              'A steady line is what you want: a jump or a long flat stretch says the result depends on a few periods.')

        a, b = st.columns(2)
        with a:
            dd = data.drawdown(r['net_ret'])
            fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill='tozeroy', line=dict(color=P['red'], width=1), fillcolor=ui.rgba('red', 0.15), name='drawdown'))
            st.markdown('### Drawdown')
            chart(style(fig, 280, pct_y=True, yfmt='.1%'), 'How far below its last peak the book is, day by day.',
                  'The depth (worst point) and the length (time to recover) both matter. Investors leave during long drawdowns.')
        with b:
            y = data.yearly(run)
            if not y.empty:
                fig = go.Figure(go.Bar(x=y['year'].astype(str), y=y['net_return'],
                                       marker_color=[GREEN if v >= 0 else RED for v in y['net_return']],
                                       customdata=np.c_[y['sharpe_net'], y['cost_bps']],
                                       hovertemplate='%{y:.1%}<br>Sharpe %{customdata[0]:.2f}<br>cost %{customdata[1]:.0f} bps<extra></extra>'))
                st.markdown('### Year by year')
                chart(style(fig, 280, pct_y=True), 'Net return of each calendar year (hover for the Sharpe and the cost).',
                      'A real effect works in most years. One great year and many flat ones is a warning sign.')

        a, b = st.columns(2)
        with a:
            cm = m.get('sharpe_vs_cost_multiplier') or {}
            if cm:
                xs = list(cm)
                fig = go.Figure(go.Scatter(x=xs, y=[cm[x] for x in xs], mode='lines+markers', line=dict(color=BLUE, width=2),
                                           marker=dict(size=9), hovertemplate='%{x}: Sharpe %{y:.2f}<extra></extra>'))
                fig.add_hline(y=0, line=dict(color=GREY, width=1))
                st.markdown('### What if trading cost more?')
                chart(style(fig, 280), 'Sharpe with costs at 0×, 1× (the model), 2× and 3×.',
                      'Cost models are always optimistic. A strategy you would trade live keeps a positive Sharpe at 2× costs.')
        with b:
            fig = go.Figure()
            fig.add_scatter(x=r.index, y=r['long_ret'].cumsum(), name='long side', line=dict(color=BLUE, width=2))
            fig.add_scatter(x=r.index, y=r['short_ret'].cumsum(), name='short side', line=dict(color=ORANGE, width=2))
            st.markdown('### Long side vs short side')
            chart(style(fig, 280, pct_y=True), 'Cumulative contribution of each side (simple sum, before costs).',
                  'If all the money comes from the short side, check borrow costs and short squeezes: shorts are harder to trade.')

        fl = data.factor_loadings(run, used)
        if not fl.empty:
            fr = m.get('factor_regression') or {}
            fig = go.Figure(go.Bar(y=fl.index, x=fl['beta'], orientation='h', marker_color=BLUE,
                                   customdata=np.c_[fl['t'], fl['contribution_ann']],
                                   hovertemplate='beta %{x:.2f}<br>t %{customdata[0]:.1f}<br>adds %{customdata[1]:.1%} a year<extra></extra>'))
            fig.update_yaxes(autorange='reversed')
            st.markdown('### Where the return comes from')
            chart(style(fig, 260),
                  f'Exposure to known factors. What is left: alpha {fmt(fr.get("alpha_ann"), "spct")} a year '
                  f'(t {fmt(fr.get("alpha_t"))}), R² {fmt(fr.get("r2"))}.',
                  'A book can look great only because it holds cheap known factors (low volatility, momentum...). '
                  'The alpha is what remains after them: that is the part you can claim as new.')

# ----------------------------------------------------------------------------- Portfolio
with tab_pf:
    pf_run = runs_dir / st.session_state.run if st.session_state.run else None
    diag = data.weights_diag(pf_run) if pf_run else pd.DataFrame()
    if diag.empty:
        st.write('No run with portfolio weights (stage 08) on this dataset yet.')
    else:
        wc = data.stage_config(pf_run, 'weights').get('portfolio_config') or {}
        bc = data.stage_config(pf_run, 'backtest').get('backtest_config') or {}
        st.markdown(f'### How the book of {pf_run.name} is built<span class="pill">change the run in Run detail</span>',
                    unsafe_allow_html=True)
        capped = diag['leverage_capped'].mean()
        diag['turn_share'] = diag['turnover'] / diag['gross']       # one-way turnover as a share of the book
        k = st.columns(3) + st.columns(3)
        k[0].metric('Stocks held', f'{diag["n_tickers"].median():.0f}', help='Median number of stocks in the book')
        k[1].metric('Clusters', f'{diag["n_clusters"].median():.0f}', help='Groups of stocks that move together (07)')
        k[2].metric('Gross', f'{diag["gross"].median():.1f}×', help='Sum of |weight|. 4× = 200% long + 200% short')
        k[3].metric('Ex-ante vol', fmt(diag['ex_ante_vol'].median(), 'pct'), help='Risk the risk model predicts, per year')
        k[4].metric('Turnover / week', fmt(diag['turn_share'].median(), 'pct'),
                    help='One-way: ½ Σ|change of weight| / gross, of the TARGET book (before the partial trading of 09)')
        k[5].metric('Gross cap hit', fmt(capped, 'pct'), help='Share of dates where the leverage cap stopped the vol target')

        spread = (bc.get('spread_kwargs') or {}).get('spread_bps', '?')
        st.code(f'''\
 score per stock (06)    higher = buy, lower = sell
   │
 [1] raw weight          w ∝ score − mean(score):  sum(w) = 0,  sum|w| = {wc.get('base_gross', '?')}
   │
 [2] cluster cap         a cluster holds at most {wc.get('max_cluster_multiple', '?')}× its fair share of the gross
   │                     (cluster = stocks that move together, from the risk model of 07)
 [3] neutralise          long = short{', market beta = 0' if wc.get('beta_neutral') else ''}{', long = short in each cluster' if wc.get('cluster_neutral') else ''}
   │                     remove styles: {wc.get('remove_styles', '?')} (factor bets 05 did not admit)
 [4] vol target          scale ALL weights: predicted vol = {fmt(wc.get('target_vol'), 'pct')} a year (covariance of 07)
   │
 [5] leverage cap        gross ≤ {wc.get('max_gross_leverage', '?')}, hit on {fmt(capped, 'pct')} of the dates (then vol < target)
   │
 [6] trading (09)        each week, trade {fmt(bc.get('trade_rate'), 'pct')} of the way to this target book
                         costs: half-spread {spread} bps + commission {bc.get('commission_bps', '?')} bps
                                + impact {bc.get('impact_kappa', '?')}·σ·√(trade / ADV) + borrow {bc.get('borrow_bps', '?')} bps/yr on shorts
                         (AUM {bc.get('aum', 0) / 1e6:,.0f} M$)''', language=None)
        with st.expander('Why each step'):
            st.markdown('''
1. **Proportional to the score.** A stock with twice the score gets twice the weight. Subtracting the mean makes the book **dollar-neutral**: it earns the *spread* between good and bad stocks, not the market.
2. **Cluster cap.** If the best scores all sit in one group of stocks that move together (say, banks), the book becomes one hidden sector bet. The cap limits that.
3. **Neutralise.** Dollar-neutral is not enough: if the longs have a higher beta than the shorts, the book still rides the market. Projecting out the beta (and unwanted factor styles) leaves only the bet you chose. Mathematically: w ← w − Xᵀ(XXᵀ)⁻¹X w, with X the rows to remove (ones, betas, styles).
4. **Volatility target.** Scale the whole book so the risk model predicts the same risk every week. Then a calm week and a wild week weigh the same in the Sharpe, and the risk is stable.
5. **Leverage cap.** A long-short book with a low predicted vol would need huge gross to reach the target. The cap says "never more than this", for financing and for model error. When it binds, the realised vol is below target.
6. **Partial trading.** The signal lasts about 20 days, the book rebalances every 5. Trading only a quarter of the way each week cuts costs a lot and loses little signal.
''')

        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            fig.add_scatter(x=diag['date'], y=diag['ex_ante_vol'], name='predicted vol', line=dict(color=BLUE, width=2))
            fig.add_scatter(x=diag['date'], y=diag['vol_target'], name='target', line=dict(color=GREY, width=1.5, dash='dot'))
            st.markdown('### Risk: predicted vs target')
            chart(style(fig, 280, pct_y=True, yfmt='.1%'), 'Volatility a year that the risk model predicts for the book, at each rebalance.',
                  'Below the target means the leverage cap was binding: the book could not be made bigger. '
                  'Compare with the realised vol in the Run detail: a big gap means the risk model is wrong.')
        with b:
            fig = go.Figure()
            fig.add_scatter(x=diag['date'], y=diag['turn_share'], name='turnover', line=dict(color=ORANGE, width=1.5))
            st.markdown('### Turnover of the target book')
            chart(style(fig, 280, pct_y=True), 'One-way share of the target book that changes from one week to the next.',
                  'High turnover = high costs. The trading rule of 09 only trades part of it, but a signal with very high '
                  'turnover is expensive whatever you do.')

        fig = go.Figure()
        fig.add_scatter(x=diag['date'], y=diag['beta_before_neutralising'], name='beta before step 3', line=dict(color=GREY, width=1.5))
        fig.add_scatter(x=diag['date'], y=diag['beta_exposure'], name='beta after', line=dict(color=BLUE, width=2))
        st.markdown('### Market beta, before and after neutralising')
        chart(style(fig, 240), 'Market beta of the final book, in units of capital: 0.1 means that a market move of 1% changes the capital by 0.1%.',
              'Low-volatility and illiquidity books are often short the market by accident (they buy calm stocks, short wild ones). '
              'Step 3 removes that, so the return you see is not a hidden market bet.')

        st.markdown('### The book on one date')
        dates = diag['date'].tolist()
        day = st.select_slider('Rebalance date', options=dates, value=dates[-1], key='pf_day')
        w = data.weights_on(pf_run, day).sort_values('weight')
        a, b = st.columns(2)
        with a:
            top = pd.concat([w.head(10), w.tail(10)])
            fig = go.Figure(go.Bar(x=top['weight'], y=top['ticker'], orientation='h',
                                   marker_color=[BLUE if v > 0 else ORANGE for v in top['weight']],
                                   hovertemplate='%{y}: %{x:.2%}<extra></extra>'))
            chart(style(fig, 460).update_xaxes(tickformat='.1%').update_layout(hovermode='closest'), 'The 10 biggest longs (blue) and shorts (orange), as a share of capital.')
        with b:
            fig = go.Figure()
            for i, (cid, g) in enumerate(w.groupby('cluster_id')):
                fig.add_scatter(x=g['score'], y=g['weight'], mode='markers', name=f'cluster {cid}',
                                marker=dict(size=6, color=SERIES[i % len(SERIES)], opacity=0.8),
                                customdata=g['ticker'], hovertemplate='%{customdata}: score %{x:.2f}, weight %{y:.2%}<extra></extra>')
            fig.update_xaxes(title='score (06)')
            chart(style(fig, 460, pct_y=True, yfmt='.1%').update_layout(hovermode='closest'), 'Score vs final weight, one dot per stock, colour = cluster.',
                  'Without steps 2–3 the dots would sit on one straight line (weight ∝ score). The spread around the line is '
                  'what the cluster cap and the neutralising changed. A cluster far from the line was capped.')
        side = w.assign(side=np.where(w['weight'] > 0, 'long', 'short')).groupby(['cluster_id', 'side'])['weight'].sum().unstack(fill_value=0)
        fig = go.Figure()
        for col, color in (('long', BLUE), ('short', ORANGE)):
            if col in side:
                fig.add_bar(x=[f'cluster {c}' for c in side.index], y=side[col], name=col, marker_color=color)
        fig.update_layout(barmode='relative')
        chart(style(fig, 260, pct_y=True, yfmt='.0%'), 'Long and short weight in each cluster on this date.',
              'With cluster neutrality on, each cluster is long as much as it is short: the book bets on stocks INSIDE a group, '
              'not on one group against another.')

# ----------------------------------------------------------------------------- Compare
with tab_cmp:
    default = [x for x in with_bt if table.set_index('run').loc[x, 'kind'] in ('research', 'walk-forward')][:3]
    picked = st.multiselect('Runs to compare', with_bt, default=default, max_selections=6)
    same_dates = st.toggle('Same dates only', value=True)
    if picked:
        series = {p: returns(runs_dir / p, table.set_index('run').loc[p, 'period'])['net_ret'] for p in picked}
        if same_dates:
            common = pd.concat(series, axis=1).dropna()
            series = {p: common[p] for p in picked}
        fig = go.Figure()
        for i, (p, s) in enumerate(series.items()):
            fig.add_scatter(x=s.index, y=(1 + s).cumprod() - 1, name=p, line=dict(color=SERIES[i % len(SERIES)], width=2))
        st.markdown('### Growth, after costs')
        chart(style(fig, 400, pct_y=True), 'All runs start at 0 on the first common date: only the strategy differs.',
              'Runs with different dates are not comparable: a period with 2020 inside is not the same test. '
              'Keep "Same dates only" on unless you know why you turn it off.')

        rows = {p: {'Sharpe': data.sharpe(s), 'Sortino': data.sortino(s),
                    'Return per year': (1 + s).prod() ** (252 / len(s)) - 1 if len(s) else np.nan,
                    'Volatility per year': s.std() * np.sqrt(252), 'Max drawdown': data.drawdown(s).min(),
                    'Days': len(s)} for p, s in series.items()}
        cmp = pd.DataFrame(rows)
        shown = cmp.copy().astype(object)
        for name in shown.index:
            kind = 'pct' if name in ('Return per year', 'Volatility per year', 'Max drawdown') else 'num'
            shown.loc[name] = [f'{int(v)}' if name == 'Days' else fmt(v, kind) for v in cmp.loc[name]]
        st.markdown('### Side by side, on the dates above')
        st.dataframe(shown, width='stretch')
        st.markdown('<div class="caption">Computed here from the daily returns on the shown dates, so the numbers can differ '
                    'slightly from the Runs table, which uses each run\'s own period.</div>', unsafe_allow_html=True)
        c = pd.DataFrame(series).corr()
        if len(c) > 1:
            fig = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=-1, zmax=1, colorscale=diverging(),
                                       text=np.round(c.values, 2), texttemplate='%{text}', showscale=False,
                                       hovertemplate='%{y} / %{x}: %{z:.2f}<extra></extra>'))
            st.markdown('### Correlation of daily returns')
            chart(style(fig, 120 + 50 * len(c)), 'Two runs near 1 are the same bet. Low correlation = they could add to each other.')

# ----------------------------------------------------------------------------- Signals
with tab_sig:
    with_eval = [p.name for p in sorted(runs_dir.iterdir(), reverse=True) if (p / 'signal_eval' / 'selection_gates.parquet').exists()]
    if not with_eval:
        st.write('No run with a signal evaluation (stage 05) on this dataset yet.')
    else:
        default = st.session_state.run if st.session_state.run in with_eval else with_eval[0]
        run_name = st.selectbox('Run', with_eval, index=with_eval.index(default), key='sig_run')
        run = runs_dir / run_name
        rep = data.signal_report(run)
        gates = data.signal_eval(run, 'selection_gates')
        gs = rep.get('gate_summary') or {}
        k = st.columns(5)
        k[0].metric('Signals tested', len(gates))
        k[1].metric('Admitted', int(gates['selected'].sum()))
        k[2].metric('Failed: no prior', gs.get('prior', 0), help='No written economic reason in the spec')
        k[3].metric('Failed: wrong sign', gs.get('sign', 0), help='The IC has the opposite sign of the prior')
        k[4].metric('Failed: luck test', gs.get('fwer', 0), help='p_all ≥ 0.05 after Romano-Wolf and earlier trials')

        g = gates.copy()
        g['verdict'] = np.where(g['selected'], '✓ admitted', '✗ ' + g['failed_gate'].fillna('').map(
            {'prior': 'no prior', 'sign': 'wrong sign', 'fwer': 'could be luck'}).fillna(g['failed_gate'].fillna('')))
        g['direction'] = np.where(g['sign'] > 0, 'higher = buy', 'higher = sell')
        st.markdown('### The three gates of stage 05')
        st.dataframe(g[['signal', 'family', 'direction', 'mean_ic', 'p_rw', 'p_all', 'verdict']], hide_index=True, width='stretch',
                     height=36 * (len(g) + 1) + 4,           # every signal visible, no inner scroll
                     column_config={'mean_ic': st.column_config.NumberColumn('mean IC', format='%.4f'),
                                    'p_rw': st.column_config.NumberColumn('p (Romano-Wolf)', format='%.3f'),
                                    'p_all': st.column_config.NumberColumn('p (all trials)', format='%.3f')})
        st.markdown('<div class="caption">A signal enters the book only if it has a written reason, the right sign, and p (all trials) below 0.05.</div>',
                    unsafe_allow_html=True)
        with st.expander('Why this matters'):
            st.markdown('Testing many signals guarantees that some look good by chance. **p (Romano-Wolf)** corrects for the signals '
                        'tested in this run; **p (all trials)** also counts every signal tried in earlier runs. '
                        'A low mean IC can still pass if it is very stable: the test uses its t-stat, not its size.')

        iy = data.signal_eval(run, 'ic_by_year')
        if not iy.empty:
            years = [c for c in iy.columns if c.startswith('ic_')]
            sign = iy['signal'].map(dict(zip(gates['signal'], gates['sign']))).fillna(1).to_numpy()
            z = iy[years].to_numpy() * sign[:, None]
            fig = go.Figure(go.Heatmap(z=z, x=[c[3:] for c in years], y=iy['signal'], zmid=0,
                                       colorscale=diverging(), colorbar=dict(thickness=10, outlinewidth=0),
                                       hovertemplate='%{y}, %{x}: IC in the expected direction %{z:.3f}<extra></extra>'))
            fig.update_yaxes(autorange='reversed')
            st.markdown('### Does it work every year?')
            chart(style(fig, 60 + 26 * len(iy)), 'IC in the expected direction, per year of the search period. Blue = works, orange = goes the wrong way.',
                  'A real effect is blue in most years. A signal that is blue only in one or two years is fragile, even if its average passes.')

        dec = data.signal_eval(run, 'ic_decay')
        if not dec.empty:
            sel = gates.loc[gates['selected'], 'signal'].tolist()
            show = st.multiselect('Signals in the decay chart', sorted(dec['signal'].unique()), default=sel[:4])
            fig = go.Figure()
            sgn = dict(zip(gates['signal'], gates['sign']))
            for i, s in enumerate(show):
                d = dec[dec['signal'] == s].sort_values('horizon')
                fig.add_scatter(x=d['horizon'], y=d['mean'] * sgn.get(s, 1), name=s, mode='lines+markers',
                                line=dict(color=SERIES[i % len(SERIES)], width=2))
            fig.add_hline(y=0, line=dict(color=GREY, width=1))
            fig.update_xaxes(title='horizon (trading days)')
            st.markdown('### How long does the signal last?')
            chart(style(fig, 320), 'Mean IC (in the expected direction) for each forward-return horizon.',
                  'A signal that fades after 1–5 days needs fast, costly trading. One that holds at 20 days can be traded slowly and cheaply.')

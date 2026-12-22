'''
quant alpha lab: the dashboard (read-only).

    streamlit run app/dashboard.py

It only READS runs/{run_id}/ (src/dashboard/data.py). It never writes to a run and never launches the pipeline.
Tabs: Runs (all runs, one table) · Run detail · Portfolio (how the book is built) · Compare · Signals · Guide.
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config as st_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repo root, for src/ and config/
from src.dashboard import data  # noqa: E402

# ----------------------------------------------------------------------------- style
BLUE, GREY, GREEN, RED, ORANGE = '#0071E3', '#8E8E93', '#34C759', '#FF3B30', '#FF9500'
SERIES = [BLUE, ORANGE, '#AF52DE', '#5AC8FA', '#5856D6', '#FF2D55']   # green and red stay for gains and losses
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif'

st.set_page_config(page_title='quant alpha lab', layout='wide')

# Light / dark. Streamlit has no call to switch the theme, but it sends the theme options to the browser at the
# start of every run. So the toggle changes the options, then reruns once.
# shortcut: the options are server-wide, so two browser tabs share one theme. Fine for one user on localhost.
THEMES = {
    'light': {'base': 'light', 'primaryColor': BLUE, 'backgroundColor': '#FFFFFF',
              'secondaryBackgroundColor': '#F5F5F7', 'textColor': '#1D1D1F'},
    'dark': {'base': 'dark', 'primaryColor': '#0A84FF', 'backgroundColor': '#000000',
             'secondaryBackgroundColor': '#1C1C1E', 'textColor': '#F5F5F7'},
}
mode = 'dark' if st.session_state.get('dark') else 'light'
if st_config.get_option('theme.base') != mode:
    for key, value in THEMES[mode].items():
        st_config.set_option(f'theme.{key}', value)
    st.rerun()
# colours that follow the theme: card, secondary text, grid lines, axis lines
P = {'light': dict(card='#F5F5F7', text='#1D1D1F', sub='#6E6E73', grid='#F0F0F2', line='#D2D2D7'),
     'dark': dict(card='#1C1C1E', text='#F5F5F7', sub='#98989D', grid='#2C2C2E', line='#3A3A3C')}[mode]
if mode == 'dark':
    BLUE = '#0A84FF'

st.markdown(f'''<style>
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stMetric"] {{ background: {P['card']}; border-radius: 18px; padding: 16px 20px; }}
[data-testid="stMetricLabel"] p {{ color: {P['sub']}; font-size: 0.85rem; }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.02em; font-size: 1.9rem; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 1.02rem; font-weight: 500; }}
.caption {{ color: {P['sub']}; font-size: 0.9rem; margin: -0.4rem 0 0.4rem 0; }}
.pill {{ display: inline-block; background: {P['card']}; border-radius: 999px; padding: 4px 12px; margin-left: 6px;
         color: {P['text']}; font-size: 0.85rem; }}
h1 {{ font-weight: 700; letter-spacing: -0.03em; }}
h3 {{ font-weight: 600; letter-spacing: -0.01em; margin-top: 0.6rem; }}
</style>''', unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 320, pct_y: bool = False, yfmt: str = '.0%') -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT, size=13, color=P['text']), hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, bgcolor='rgba(0,0,0,0)'),
    )
    fig.update_xaxes(showgrid=False, linecolor=P['line'], ticks='')
    fig.update_yaxes(gridcolor=P['grid'], zerolinecolor=P['line'], linecolor='rgba(0,0,0,0)',
                     tickformat=yfmt if pct_y else None)
    return fig


def diverging():
    '''Orange (wrong way) → background → blue (works), for heatmaps.'''
    return [[0, ORANGE], [0.5, THEMES[mode]['backgroundColor']], [1, BLUE]]


def chart(fig, caption: str, why: str = ''):
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    st.markdown(f'<div class="caption">{caption}</div>', unsafe_allow_html=True)
    if why:
        with st.expander('Why this matters'):
            st.markdown(why)


def fmt(x, kind='num'):
    '''Numbers for people: 2.29, 11.6%, +1.9%. Missing → —.'''
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '—'
    return {'pct': f'{x:.1%}', 'spct': f'{x:+.1%}'}.get(kind, f'{x:.2f}')


PERIOD_WORD = {'pre_holdout': 'search', 'holdout': 'holdout', 'full': 'full'}

# ----------------------------------------------------------------------------- cached loaders
runs_table = st.cache_data(data.runs_table)
returns = st.cache_data(data.returns)
search_effort = st.cache_data(data.search_effort)

# ----------------------------------------------------------------------------- header
left, mid, right, far = st.columns([3, 2, 2, 1], vertical_alignment='bottom')
left.title('quant alpha lab')
far.toggle('Dark', key='dark')
sets = data.datasets()
dataset = mid.selectbox('Dataset', list(sets), index=list(sets).index('SYNTH_NL') if 'SYNTH_NL' in sets else 0)
period_label = right.segmented_control('Period', list(data.PERIODS), default='Search')
period = data.PERIODS[period_label or 'Search']
runs_dir = sets[dataset]
n_sig, n_looks = search_effort(runs_dir)
st.markdown(f'<span class="pill">{n_sig} signals tried on {dataset}</span>'
            f'<span class="pill">{n_looks} holdout looks</span>', unsafe_allow_html=True)
if period == 'holdout':
    st.info(f'You are looking at the holdout. It has been looked at {n_looks} times on this dataset, and the Sharpe range '
            'is widened for every look. Compare ideas on the search period; open the holdout only to confirm one.')

table = runs_table(runs_dir, period)
with_bt = table.loc[table['period'] != '—', 'run'].tolist()
if 'run' not in st.session_state or st.session_state.run not in with_bt:
    st.session_state.run = with_bt[0] if with_bt else None

tab_runs, tab_run, tab_pf, tab_cmp, tab_sig, tab_guide = st.tabs(
    ['Runs', 'Run detail', 'Portfolio', 'Compare', 'Signals', 'Guide'])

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
            fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill='tozeroy', line=dict(color=RED, width=1), fillcolor='rgba(255,59,48,0.15)', name='drawdown'))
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
        chart(style(fig, 240), 'Market beta of the book when its gross is 1 (before the volatility scaling of step 4).',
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

# ----------------------------------------------------------------------------- Guide
STATS_GUIDE = '''
All numbers are computed from the **daily net returns** r₁ … rₙ of stage 09 (after every cost), on the period you chose.

| Number | Formula | How to read it |
|---|---|---|
| **Sharpe** | mean(r) / std(r) × √252 | Return per unit of risk, per year. A real equity long-short book: 0.5 to 1.5. Synthetic markets give more, on purpose. |
| **95% low / high** | block bootstrap of r (blocks keep the memory of the returns) | If *low* is near 0, the Sharpe could be luck. In the holdout, the range is widened for every look (Bonferroni: z = 1.96 for 1 look, 2.39 for 3, 2.81 for 10). |
| **Sortino** | mean(r) / √(mean(min(r, 0)²)) × √252 | Like the Sharpe, but only losses are risk. Sortino ≫ Sharpe: gains are bigger than losses. |
| **Return / yr** | (Π(1 + rₜ))^(252/n) − 1 | Compounded growth per year. |
| **Vol / yr** | std(r) × √252 | Realised risk. Compare with the target of 08 (10%). |
| **Max drawdown** | minₜ ( Wₜ / max_{s≤t} Wₛ − 1 ),  Wₜ = Π(1 + r) | The worst loss from a peak. The start counts as a peak. |
| **Calmar** | return per year / abs(max drawdown) | Growth per unit of worst pain. |
| **Cost / yr** | spread + commission + impact + borrow, per year | What trading takes from the gross return. |
| **Sharpe 2× cost** | Sharpe with every cost doubled | Cost models are optimistic. Positive at 2× = robust to that error. |
| **α t, market** | rₜ = α + β·mₜ + εₜ, Newey-West t of α | Return left after the market. High is easy for a long-short book. |
| **α t, factors** | rₜ = α + Σₖ βₖ·fₖ,ₜ + εₜ, f = market, momentum, low volatility, illiquidity, reversal | The honest test of "new": the return left after the cheap known factors. Above 2 = probably real and new. |

**Signals (stage 05)**

| Number | Formula | How to read it |
|---|---|---|
| **IC** | rank correlation(signal, next return) across the stocks of ONE date | Does the signal order the stocks well that day? 0.02 is a useful real signal. |
| **mean IC** | average of the daily IC over the search period | Small but stable beats big but noisy. |
| **p (Romano-Wolf)** | step-down bootstrap of the max t-stat over all signals of the run | Corrects for testing many signals at once (family-wise error). |
| **p (all trials)** | p_RW × (K + earlier trials) / K | Also counts every signal tried in earlier runs on this dataset. The gate: below 0.05. |
| **signals tried / holdout looks** (pills at the top) | counted from the run folders | Every try is a chance to be lucky. The folder remembers, you do not. |
'''

CHARTS_GUIDE = '''
| Chart | Where | What to look for | Warning sign |
|---|---|---|---|
| **Growth of the book** | Run detail | a steady line; the gap before / after costs | one jump makes the whole result; a long flat part |
| **Drawdown** | Run detail | depth and time to recover | a drawdown that lasts years |
| **Year by year** | Run detail | positive in most years | one great year, the rest flat |
| **What if trading cost more?** | Run detail | Sharpe still positive at 2× | Sharpe falls to 0 at 2×: the edge is the cost model |
| **Long vs short side** | Run detail | both sides earn | all from the shorts: borrow and squeeze risk |
| **Where the return comes from** | Run detail | small factor bars, alpha left | big low-vol or illiquidity bar, alpha ≈ 0 |
| **Risk: predicted vs target** | Portfolio | close to the 10% target | far below: the leverage cap binds |
| **Turnover** | Portfolio | stable, moderate | spikes: the score jumps from week to week |
| **Market beta** | Portfolio | after ≈ 0 | before is large: without step 3 it is a market bet |
| **Score vs weight** | Portfolio | dots near one line | one cluster far off: it was capped |
| **Does it work every year?** | Signals | blue in most years | blue in 1–2 years only |
| **How long does the signal last?** | Signals | IC holds to 20 days | IC only at 1 day: costs will eat it |
| **Correlation** | Compare | low between ideas | near 1: the same bet twice |
'''

STRATEGY_GUIDE = '''
**One idea = one file in `strategies/`.** The file name is the signal name.

```
 1. write      strategies/my_idea.py        prior (FAMILY, SIGN, INTUITION, REFERENCE) + def signal(f)
 2. alone      python scripts/pipeline/run_experiment.py --date 2026-12-21 --tag my_idea --spec strategies/my_idea.py
 3. in book    python scripts/pipeline/run_experiment.py --date 2026-12-21 --tag my_idea_book --spec strategies/my_idea.py --with_base
 4. look       Runs tab: both runs, then Compare: alone vs book vs the base run
```

- **Write the prior first.** SIGN and INTUITION are fixed before 05 sees the data. Changing them after the result is data mining (and git shows it).
- **No look-ahead.** The value of date t may use data up to the close of t. Stage 04 recomputes the signal without the later half of the dates: if one value changes, it refuses the file. The future columns (`fwdret…`) are removed before `signal(f)` sees the data.
- **Every version counts.** The code hash is part of the spec: an edited file is a new trial in p (all trials).
- **Columns you can use:** open, high, low, close, close_raw, volume, open_adj, logret, mkt_logret, beta60/252, mom…, vol…, dollar_volume, log_adv… (`features.parquet` of the dataset).
- **The data is sorted by ticker, then date.** Use `.over('ticker')` for anything over time, e.g. `pl.col('logret').rolling_mean(20).over('ticker')`.
'''

with tab_guide:
    section = st.segmented_control('Guide', ['Statistics', 'Charts', 'Strategies', 'Pipeline'], default='Statistics',
                                   label_visibility='collapsed')
    if section == 'Statistics':
        st.markdown(STATS_GUIDE)
    elif section == 'Charts':
        st.markdown(CHARTS_GUIDE)
    elif section == 'Strategies':
        st.markdown(STRATEGY_GUIDE)
        st.markdown('### Strategy files')
        st.dataframe(data.strategies(), hide_index=True, width='stretch')
        example = data.ROOT / 'strategies' / 'max_return.py'
        if example.exists():
            with st.expander('The example file: strategies/max_return.py'):
                st.code(example.read_text(), language='python')
    elif section == 'Pipeline':
        doc = (data.ROOT / 'docs' / 'methodology.md').read_text()
        parts = doc.split('\n## ')
        titles = [p.splitlines()[0] for p in parts[1:]]
        pick = st.selectbox('Step', titles, index=next((i for i, t in enumerate(titles) if t.startswith('08')), 0))
        st.markdown('## ' + parts[1 + titles.index(pick)])
        st.markdown('<div class="caption">From docs/methodology.md.</div>', unsafe_allow_html=True)

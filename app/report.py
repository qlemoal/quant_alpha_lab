'''Charts of a daily P&L, shared by the pages Strategy and Portfolio.'''
import numpy as np
import pandas as pd
import streamlit as st
import ui
from ui import P, fmt

from src.lab import book


def drawdown(net: pd.Series) -> pd.Series:
    w = (1 + net).cumprod()
    return w / w.cummax().clip(lower=1) - 1


def why_low_vol(rep: dict, settings: dict, weights) -> None:
    '''One line when the volatility is far below the target, because the target positions sit at the leverage limit.'''
    cap, vol = book.configs(settings)[0]['max_gross_leverage'], rep['metrics']['ann_vol']
    if not cap or vol > 0.8 * settings['target_vol']:
        return
    g = pd.read_parquet(weights, columns=['date', 'weight']).assign(weight=lambda x: x['weight'].abs()).groupby('date')['weight'].sum()
    at = float((g > 0.99 * cap).mean())
    if at > 0.5:
        ui.caption(f'<b>Why {vol:.1%} volatility and not {settings["target_vol"]:.0%}?</b> The positions hedge each other so well that {settings["target_vol"]:.0%} would need more than '
                   f'{cap:g} $ of stocks per $ of capital. That limit stops it on {at:.0%} of the dates. The return is lower too, the Sharpe hardly changes.')


def headline(rep: dict) -> None:
    m, t = rep['metrics'], rep['tail']
    lo, hi = m.get('sharpe_ci95') or (None, None)
    k = st.columns(8)
    k[0].metric('Sharpe, net', fmt(m['sharpe']), help=f'Return / risk, per year. 95% range {fmt(lo)} to {fmt(hi)} (block bootstrap)')
    k[1].metric('Return / year', fmt(m['ann_return'], 'pct'), help='Compounded, after costs')
    k[2].metric('Volatility', fmt(m['ann_vol'], 'pct'), help='Realised risk per year. Below the target: partial trading mixes old and new targets')
    k[3].metric('Max drawdown', fmt(m['max_drawdown'], 'pct'), help='Worst fall from a peak')
    k[4].metric('Cost / year', fmt(m['cost_ann'], 'pct'), help='Spread, impact, commission and borrow')
    k[5].metric('Turnover / year', f'{fmt(m["annual_turnover"])}×', help='One-way: how many times the capital is traded')
    k[6].metric('Sortino', fmt(t['sortino']), help='Like the Sharpe, but only the losses count as risk')
    k[7].metric('Bad day (1 in 20)', fmt(t['es95'], 'pct'), help='Average loss on the worst 5% of the days (expected shortfall)')


def growth(r: pd.DataFrame, key: str) -> None:
    '''r: date index, columns gross_ret, cost, net, long_ret, short_ret.'''
    ui.growth({'after costs': (r['net'], 'blue'), 'before costs': (r['gross_ret'], 'orange')}, 'Growth of 100 $', 'Search period. The gap between the lines is what trading costs.',
              'One jump that makes the whole result is an event, not a strategy. A long flat part at the end can mean that the effect is dead.', key)


def under_water(net: pd.Series, rep: dict, key: str) -> None:
    dd = drawdown(net)
    f = ui.fig(260, y='.0%')
    f.add_scatter(x=dd.index, y=dd, fill='tozeroy', line=dict(color=P['red'], width=1), fillcolor=ui.rgba('red', 0.15), name='below the peak')
    ui.chart('Drawdowns', f, 'Distance to the last peak, day by day.', 'Depth and length both matter: people stop a strategy that is under water for two years, also when it is small.', key=f'{key}_dd')
    if rep['drawdowns']:
        t = pd.DataFrame(rep['drawdowns'])
        t['depth'] = [fmt(v, 'pct') for v in t['depth']]
        t['end'] = t['end'].fillna('not yet')
        st.dataframe(t[['depth', 'start', 'bottom', 'end', 'days']].rename(columns={'end': 'recovered'}), hide_index=True, width='stretch')


def months(rep: dict, key: str) -> None:
    t = pd.DataFrame(rep['months']).pivot(index='year', columns='month', values='ret').reindex(columns=range(1, 13))
    top = max(0.01, float(np.nanquantile(np.abs(t.to_numpy()), 0.98)))
    f = ui.fig(max(200, 60 + 24 * len(t)), hover='closest')
    f.add_heatmap(z=t.to_numpy(), x=list('JFMAMJJASOND'), y=[str(y) for y in t.index], zmin=-top, zmax=top, colorscale=ui.diverging(), showscale=False, xgap=2, ygap=2,
                  customdata=np.tile(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], (len(t), 1)),
                  hovertemplate='%{customdata} %{y}: %{z:.1%}<extra></extra>', text=[[fmt(v, 'pct') if np.isfinite(v) else '' for v in r] for r in t.to_numpy()],
                  texttemplate='%{text}' if len(t) <= 12 else None, textfont=dict(size=11))
    f.update_xaxes(type='category', tickvals=list(range(12)), ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    f.data[0].x = list(range(12))
    f.update_yaxes(autorange='reversed', type='category')
    ui.chart('Month by month', f, 'Net return of each month. Blue = gain, orange = loss.', 'A real effect is mostly blue, everywhere. All the blue in one or two years is a warning.', key=f'{key}_months')


def luck_sharpe(rep: dict, key: str) -> None:
    d, m = rep['sharpe_draws'], rep['metrics']
    f = ui.fig(260, hover='closest')
    f.add_bar(x=d['x'], y=d['n'], marker_color=[P['blue'] if x > 0 else P['orange'] for x in d['x']], hovertemplate='Sharpe %{x:.2f}<extra></extra>')
    f.update_layout(bargap=0.04, barcornerradius=0)
    f.add_vline(x=m['sharpe'], line=dict(color=P['text'], width=1.5, dash='dot'), annotation_text='measured')
    ui.chart('The Sharpe you could have seen', f, f'1000 other histories, made from blocks of the same days. The Sharpe is below zero in {fmt(d["below_zero"], "pct")} of them.',
             'One backtest is one draw. We cut the history in blocks (so calm and nervous periods stay together), shuffle the blocks and compute the Sharpe again. '
             'The width shows how little a few years can tell. Blocks and not single days: single days would hide the memory of the market and make the range too narrow.', key=f'{key}_boot')


def regimes(rep: dict, key: str) -> None:
    t = rep['regimes']
    f = ui.fig(260, hover='closest')
    f.add_bar(x=[r['name'] for r in t], y=[r['sharpe'] for r in t], marker_color=P['blue'], customdata=[[r['ret_ann'], r['days']] for r in t],
              hovertemplate='%{x}: Sharpe %{y:.2f}<br>return %{customdata[0]:.1%} a year<br>%{customdata[1]} days<extra></extra>')
    ui.chart('In which market does it earn?', ui.zero(f), 'Sharpe by state of the market. Calm / nervous = volatility of the last 60 days, in three equal parts.',
             'A strategy that earns only in calm markets is often an insurance seller: small gains, then one big loss. Know it before you size it.', key=f'{key}_reg')


def factors(rep: dict, key: str) -> None:
    r = rep['factors'] or {}
    if 'loadings' not in r:
        return st.info('Too few days for a factor regression.')
    names = {'market': 'market', 'momentum': 'momentum', 'low_volatility': 'low volatility', 'illiquidity': 'illiquidity', 'reversal': 'reversal'}
    L = r['loadings']
    f = ui.fig(280, x='.1%', hover='closest')
    y = [names.get(k, k) for k in L] + ['alpha (what is left)']
    x = [v['contribution_ann'] for v in L.values()] + [r['alpha_ann']]
    f.add_bar(y=y, x=x, orientation='h', marker_color=[P['orange']] * len(L) + [P['blue']],
              customdata=[[v['beta'], v['t'] or 0] for v in L.values()] + [[np.nan, r['alpha_t'] or 0]],
              hovertemplate='%{y}: %{x:.1%} a year<br>exposure %{customdata[0]:.2f}, t %{customdata[1]:.1f}<extra></extra>')
    f.update_yaxes(autorange='reversed')
    f.update_layout(showlegend=False)
    ui.chart('Where the return comes from', ui.zero(f, 0), f'Return per year from each known factor, and what is left: alpha {fmt(r["alpha_ann"], "spct")}, t = {fmt(r["alpha_t"])}. The factors explain {fmt(r["r2"], "pct")} of the moves.',
             'Known factors can be bought cheaply, so they are not skill. The blue bar is the part you can call new. Its t-stat should be above 2 (Newey-West errors). '
             'The factors here pay no trading cost and the strategy does: that is strict for a fast strategy.', key=f'{key}_fac')


def costs(rep: dict, key: str) -> None:
    m, c = rep['metrics'], rep['costs']
    g3 = ui.grid(3, f'{key}_costs')
    with next(g3):
        x = ['before costs', 'spread', 'impact', 'commission', 'borrow', 'after costs']
        g = m['gross_return_simple_ann']
        f = ui.fig(290, y='.1%', hover='closest')
        f.add_waterfall(x=x, y=[g, -c['spread'], -c['impact'], -c['commission'], -c['borrow'], 0], measure=['absolute'] + ['relative'] * 4 + ['total'],
                        increasing=dict(marker=dict(color=P['blue'])), decreasing=dict(marker=dict(color=P['orange'])), totals=dict(marker=dict(color=P['blue'])),
                        connector=dict(line=dict(color=P['line'], width=1)), hovertemplate='%{x}: %{y:.2%}<extra></extra>')
        ui.chart('What trading takes', f, 'Return per year, from before to after costs (simple sum).',
                 '**Spread**: the price of trading now. **Impact**: your own trade moves the price, more when it is large against the daily volume (square-root law). **Commission**: the broker. **Borrow**: the fee to hold short positions.', key=f'{key}_water')
    with next(g3):
        s = m['sharpe_vs_cost_multiplier']
        f = ui.fig(290, hover='closest', xt='cost, compared with the assumption')
        ui.line(f, [k.replace('x', '×') for k in s], list(s.values()), 'Sharpe', mode='lines+markers', marker=dict(size=9))
        ui.chart('What if costs are higher?', ui.zero(f), 'Sharpe with every cost multiplied by 0, 1, 2 and 3.', 'Cost models are optimistic. You want a positive Sharpe at 2×.', key=f'{key}_mult')
    if rep.get('capacity'):
        with next(g3):
            capacity(rep, key)


def capacity(rep: dict, key: str) -> None:
    t = rep['capacity']
    f = ui.fig(280, hover='closest', xt='money managed')
    ui.line(f, [fmt(r['aum'], 'usd') for r in t], [r['sharpe'] for r in t], 'Sharpe', mode='lines+markers', marker=dict(size=9), customdata=[r['ret_ann'] for r in t],
            hovertemplate='%{x}: Sharpe %{y:.2f}, return %{customdata:.1%}<extra></extra>')
    ui.chart('How much money can it hold?', ui.zero(f), 'Sharpe after costs for different amounts of money.', 'More money = larger trades = more impact. Where the line crosses zero, the strategy only pays its brokers. '
             'A fund looks at this number early: a Sharpe of 3 with 10 M$ is worth less than 1 with 5 B$.', key=f'{key}_cap')


def holdout(ds, kind: str, ident: str, res: dict, search: pd.Series) -> None:
    '''The locked period: a short explanation, a double confirmation, then the result.'''
    from src.lab.dataset import read_json
    folder = ds.lab / ('evaluations' if kind == 'eval' else 'books') / ident
    h, key = read_json(folder / 'holdout.json'), f'holdout_{ds.name}'
    looks = st.session_state['count']['looks']
    if h is None:
        st.markdown(f'### Locked: {ds.periods["holdout_start"]} → {ds.periods["last"]}')
        st.markdown('These 3 years were never used: not for a chart, not for a p-value, not to fit a model. They can answer **one** honest question: '
                    '*does it still work on data that nobody looked at?*\n\n'
                    f'Every look makes this exam easier to pass by luck, so every look is written in the ledger and widens the range of all of them. Looks so far: **{looks}**. '
                    'Open it when you have decided: the code is final, and you would trade it.')
        st_ = ui.job_view(key, 'Opening the holdout')
        if st_ != 'running':
            sure = st.checkbox('The code is final. I will not change it after I see the result.', key=f'sure_{ident}')
            if st.button('Open the holdout', disabled=not sure, type='primary'):
                ui.job_start(key, ['holdout', f'{kind}:{ident}'], ds.name)
                st.rerun()
        return
    m = h['metrics']
    lo, hi = m.get('sharpe_range_all_looks') or m['sharpe_ci95']
    k = st.columns(4)
    k[0].metric('Sharpe in the holdout', fmt(m['sharpe']), delta=f'search: {fmt(res["metrics"]["sharpe"])}', delta_color='off', delta_arrow='off')
    k[1].metric('Range, all looks', f'{fmt(lo)} to {fmt(hi)}', help=f'95% range, widened for {h["looks"]} looks')
    k[2].metric('Return per year', fmt(m['ann_return'], 'pct'))
    k[3].metric('Max drawdown', fmt(m['max_drawdown'], 'pct'))
    ui.checks([('pass' if ok else 'fail', t.split(':')[0].capitalize(), t.split(':', 1)[1].strip()) for ok, t in h['checks']])
    net = pd.Series(h['returns']['net'], index=pd.to_datetime(h['returns']['date']))
    ui.growth({'search': (pd.concat([search, net]), 'blue')}, 'Search, then holdout', f'Opened on {h["when"][:10]}, look number {h["looks"]} on this dataset.',
              'The slope of the two parts should look alike. A lower Sharpe is normal: the search period is where the idea was chosen.', f'hold_{ident}', split=net.index[0])

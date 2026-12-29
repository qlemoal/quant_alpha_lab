'''What data do I have? Shared by the pages Data, Features and Design. No return of the future is ever read here.'''
import pandas as pd
import polars as pl
import streamlit as st
import ui
from ui import P

from src.lab import sources
from src.lab.check import preview
from src.lab.features import describe


@st.cache_data(show_spinner='Looking at the data sources ...')
def info(name: str, entry: dict) -> dict:
    try:
        return sources.describe(entry)
    except Exception as e:                                  # a moved folder must not stop the page: shown in the table
        return {'error': f'{type(e).__name__}: {e}', 'tickers': [], 'columns': {}}


def all_info() -> dict:
    return {n: (e, info(n, e)) for n, e in sources.registry().items()}


def snippet(name: str, e: dict, d: dict) -> str:
    col = next(iter(c for c in d['columns'] if c not in ('time', 'ticker', 'asset_type')), 'column')
    if e['kind'] == 'ticks':
        fields = [c for c in d['columns'] if c not in ('ticker', 'time')]
        return f"SOURCE = '{name}'\n\ndef daily(t):              # t: time, {', '.join(fields)}\n    return t['{fields[0] if fields else 'x'}'].mean()"
    return f"d.source('{name}', '{col}')"


def features(ds) -> pd.DataFrame:
    '''One row per feature that a strategy can use on this dataset.'''
    mods = ds.custom[1]
    names = [c for c in ds.lf.collect_schema().names() if c not in ('ticker', 'date')]
    return pd.DataFrame([{'feature': c, 'group': m.GROUP, 'what it is': m.DESCRIPTION, 'made by': f'you ({m.NAME}.py)' + (f', ticks: {m.SOURCE}' if m.SOURCE else '')}
                         for c, m in mods.items()]
                        + [{'feature': c, 'group': describe(c)[0], 'what it is': describe(c)[1], 'made by': 'stage 03'} for c in names if not c.startswith('fwd')])


def version(ds) -> str:
    return '-'.join(sorted({m.CODE_HASH for m in ds.custom[1].values()}))


@st.cache_data(show_spinner='Reading the feature ...')
def look(dataset: str, name: str, version: str, _ds) -> dict:
    s = _ds.panel()[name].s.cast(pl.Float64)
    if s.null_count() == len(s):
        raise ValueError(f'{name} has no value for the stocks of {dataset}')
    df = _ds.labels.select('ticker', 'date').with_columns(x=s).filter(_ds.labels['investable'])
    per = df.group_by('date').agg(pl.col('x').count().alias('n'), pl.len().alias('all')).sort('date')
    return preview(df, per, [], name)


def show_feature(ds, name: str, key: str, narrow: bool = False) -> None:
    '''Values, coverage, three stocks. narrow: one small chart under the other.'''
    try:
        p = look(ds.name, name, version(ds), ds)
    except Exception as e:                                  # user code
        st.info(str(e))
        return
    live = [d for d, n in zip(p['coverage']['date'], p['coverage']['n']) if n]
    ui.pills(f'from {live[0]}', f'to {live[-1]}', f'{max(p["coverage"]["n"])} stocks at most')
    h = 170 if narrow else 250
    cells = iter([st.container()] * 3) if narrow else ui.grid(3, f'feature_{key}')
    with next(cells):
        f = ui.fig(h)
        ui.line(f, p['coverage']['date'], p['coverage']['all'], 'investable', 'orange', 1.5, 'dot')
        ui.line(f, p['coverage']['date'], p['coverage']['n'], 'with a value')
        ui.chart('Coverage', f, 'Stocks with a value, per day.', key=f'{key}_cov')
    with next(cells):
        f = ui.fig(h)
        for k, (t, g) in enumerate(p['stocks'].items()):
            ui.line(f, g['date'], g['x'], t, ui.SERIES[k], 1.5)
        ui.chart('Three stocks', f, 'The value over time.', key=f'{key}_three')
    with next(cells):
        f = ui.fig(h, hover='closest')
        f.add_bar(x=p['hist']['x'], y=p['hist']['n'], marker_color=P['blue'])
        f.update_layout(bargap=0.04, barcornerradius=0)
        ui.chart('Values', f, 'All values (the most extreme 1% is cut).', key=f'{key}_hist')


def browser(ds, pages) -> None:
    '''The narrow data panel next to the editor of the page Design.'''
    a, b = st.tabs(['Features', 'Other sources'])
    with a:
        q = st.text_input('Search', placeholder='volatility, mom, yours ...', key='browse_q', label_visibility='collapsed')
        t = features(ds)
        t = t[t.apply(lambda r: q.lower() in ' '.join(r).lower().replace('you (', 'yours ('), axis=1)]
        ev = st.dataframe(t[['feature', 'what it is']], hide_index=True, width='stretch', height=300, on_select='rerun', selection_mode='single-row', key='browse_table',
                          column_config={'feature': st.column_config.TextColumn(width='small')})
        if ev.selection.rows and ev.selection.rows[0] < len(t):
            r = t.iloc[ev.selection.rows[0]]
            st.code(f"d['{r['feature']}']", language='python')
            ui.caption(ui.esc(r['what it is']) + f' Made by {r["made by"]}.')
            show_feature(ds, r['feature'], 'browse', narrow=True)
        else:
            ui.caption('Select a row: you see its dates, its values and the code to use it.')
        st.page_link(pages['features'], label='Make a new feature')
    with b:
        own = set(ds.labels['ticker'].unique()) if len(sources.connected()) else set()
        for n, (e, d) in all_info().items():
            if n == ds.name:
                continue
            with st.expander(f'{n} · {e["kind"]}'):
                if 'error' in d:
                    st.warning(d['error'])
                    continue
                k = len(own & set(d['tickers']))
                st.markdown(f'{e["about"]}  \n**{d["first"]} → {d["last"]}** · {len(d["tickers"])} stocks, **{k} also in {ds.name}**  \nColumns: '
                            + ', '.join(f'`{c}`' for c in list(d['columns'])[:14]))
                st.code(snippet(n, e, d), language='python')
        ui.caption('Tick data goes in a <b>feature</b> file first (one number per day), then a strategy uses the feature.')
        st.page_link(pages['data'], label='Open the page Data')

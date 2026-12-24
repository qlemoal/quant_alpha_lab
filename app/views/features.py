'''Features: what is available, and a place to add your own.'''
import editor
import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
import ui
from ui import P

from src.lab.check import preview
from src.lab.features import FOLDER, custom_features, describe
from src.lab.templates import FEATURE

ds, pages = st.session_state['ds'], st.session_state['pages']
KEY = f'feature_{ds.name}'
makers, mods, errors = custom_features()
base = [c for c in ds.lf.collect_schema().names() if c not in ('ticker', 'date')]
look, add = st.tabs(['All features', 'Add my own'])


@st.cache_data(show_spinner='Reading the feature ...')
def view(dataset: str, name: str, version: str) -> dict:
    s = ds.panel()[name].s.cast(pl.Float64)
    df = ds.labels.select('ticker', 'date').with_columns(x=s).filter(ds.labels['investable'])
    per = df.group_by('date').agg(pl.col('x').count().alias('n'), pl.len().alias('all')).sort('date')
    return preview(df, per, [], name)


@st.cache_data(show_spinner='Comparing the features ...')
def corr(dataset: str, names: tuple, version: str) -> list:
    d = ds.panel()
    days = d.keys['date'].unique().sort()[::40].to_list()
    keep = pl.Series(d.keys['date'].is_in(days) & ds.labels['investable'])
    df = d.keys.filter(keep).with_columns([d[c].s.cast(pl.Float64).filter(keep).alias(c) for c in names])
    r = df.with_columns([pl.col(c).rank().over('date') for c in names])
    z = r.with_columns([((pl.col(c) - pl.col(c).mean().over('date')) / pl.col(c).std().over('date')).fill_nan(None) for c in names])
    return pd.DataFrame(z.select(names).to_pandas()).corr().to_numpy().tolist()


version = '-'.join(sorted({m.CODE_HASH for m in mods.values()}))
with look:
    tab = pd.DataFrame([{'feature': c, 'group': m.GROUP, 'what it is': m.DESCRIPTION, 'from': f'custom_features/{m.NAME}.py'} for c, m in mods.items()]
                       + [{'feature': c, 'group': describe(c)[0], 'what it is': describe(c)[1], 'from': 'stage 03'} for c in base])
    for f, e in errors.items():
        st.error(f'custom_features/{f}.py is left out: {e}')
    ev = st.dataframe(tab, hide_index=True, width='stretch', height=380, on_select='rerun', selection_mode='multi-row', key='feat_table')
    ui.caption('Use any of them in a strategy with <b>d[\'name\']</b>. Select one row to see it, several to see how much they repeat each other. No return is used on this page.')
    names = tab.iloc[ev.selection.rows]['feature'].tolist()
    if len(names) == 1:
        p = view(ds.name, names[0], version)
        a, b, c = st.columns(3)
        with a:
            f = ui.fig(250, hover='closest')
            f.add_bar(x=p['hist']['x'], y=p['hist']['n'], marker_color=P['blue'])
            f.update_layout(bargap=0.04, barcornerradius=0)
            ui.chart('Values', f, 'All values (the most extreme 1% is cut).')
        with b:
            f = ui.fig(250)
            ui.line(f, p['coverage']['date'], p['coverage']['all'], 'investable stocks', 'orange', 1.5, 'dot')
            ui.line(f, p['coverage']['date'], p['coverage']['n'], 'with a value')
            ui.chart('Coverage', f, 'Stocks with a value, per day.')
        with c:
            f = ui.fig(250)
            for k, (t, g) in enumerate(p['stocks'].items()):
                ui.line(f, g['date'], g['x'], t, ui.SERIES[k], 1.5)
            ui.chart('Three stocks', f, 'The value over time.')
    elif len(names) > 1:
        names = names[:20]
        z = np.array(corr(ds.name, tuple(names), version))
        f = ui.fig(160 + 28 * len(names), hover='closest')
        f.add_heatmap(z=z, x=names, y=names, zmin=-1, zmax=1, colorscale=ui.diverging(), text=np.round(z, 2), texttemplate='%{text}', showscale=False)
        f.update_yaxes(autorange='reversed')
        ui.chart('Do they say the same thing?', f, 'Rank correlation across the stocks of the same day.',
                 'Two features near +1 or −1 carry the same information. A linear model then splits the weight between them at random, and the importance of each one looks too small.')

with add:
    ui.caption('One file = one measurement. As soon as it is saved, every strategy and every model can use it. You do not need to run stage 03 again.')
    name = editor.bar(FOLDER, {'A window feature': FEATURE}, 'feature')
    if not name:
        st.info('No feature of your own yet. Press **New**.')
        st.stop()
    a, b = st.columns([3, 2], gap='large')
    job, ans = ui.JOBS.get(KEY), ui.job_answer(KEY)
    mine = job and job['args'][1] == name
    bad = next((c for c in (ans or {}).get('checks', []) if c['status'] == 'fail'), None) if mine else None
    with a:
        state = editor.edit(FOLDER, name, bad and bad['line'], bad['text'] if bad else '', height=380)
        editor.status(state)
    with b:
        x, y = st.columns(2)
        if x.button('Save', width='stretch', disabled=state['saved'], key='save_feature'):
            editor.save(FOLDER, name)
            ds.__dict__.pop('custom', None)
            st.rerun()
        if y.button('Test', type='primary', width='stretch', disabled=ui.job_running(KEY) or state['conflict'], key='test_feature'):
            editor.save(FOLDER, name)
            ds.__dict__.pop('custom', None)
            ui.job_start(KEY, ['testfeature', name], ds.name)
            st.rerun()
        s = ui.job_view(KEY, f'Testing {job["args"][1]}' if job else '')
        if s == 'done' and mine:
            st.markdown('**No bug found.**' if ans['ok'] else '**There is a bug.**')
            ui.checks([(c['status'], c['name'], c['text'] + (f' (line {c["line"]})' if c['line'] else '')) for c in ans['checks']], narrow=True)
        elif s == 'none':
            st.markdown('The parts of the file: **GROUP** and **DESCRIPTION** (for the list), **WINDOWS** (one column per window), and **feature(d, window)**. '
                        'The functions are the same as in a strategy: `ts_mean`, `cs_rank`, ...')

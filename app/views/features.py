'''Features: measurements. The list, and the place to write your own.'''
import catalog
import editor
import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
import ui

from src.lab.features import FOLDER, custom_features
from src.lab.templates import FEATURES

ds, pages = st.session_state['ds'], st.session_state['pages']
KEY = f'feature_{ds.name}'
ui.caption('A <b>feature</b> is a measurement: one number per stock and day, known at the close. It has no opinion and no P&L. A <b>strategy</b> turns features into an opinion.')
look, add = st.tabs(['All features', 'Write a feature'])


@st.cache_data(show_spinner='Comparing the features ...')
def corr(dataset: str, names: tuple, version: str) -> list:
    d = ds.panel()
    days = d.keys['date'].unique().sort()[::40].to_list()
    keep = pl.Series(d.keys['date'].is_in(days) & ds.labels['investable'])
    df = d.keys.filter(keep).with_columns([d[c].s.cast(pl.Float64).filter(keep).alias(c) for c in names])
    r = df.with_columns([pl.col(c).rank().over('date') for c in names])
    z = r.with_columns([((pl.col(c) - pl.col(c).mean().over('date')) / pl.col(c).std().over('date')).fill_nan(None) for c in names])
    return pd.DataFrame(z.select(names).to_pandas()).corr().to_numpy().tolist()


with look:
    for f, e in custom_features()[2].items():
        st.error(f'custom_features/{f}.py is left out: {e}')
    tab = catalog.features(ds)
    ev = st.dataframe(tab, hide_index=True, width='stretch', height=380, on_select='rerun', selection_mode='multi-row', key='feat_table')
    ui.caption('In a strategy: <b>d[\'name\']</b>. Select one row to see it, several to see how much they repeat each other. No return is used on this page, so looking is free.')
    names = tab.iloc[ev.selection.rows]['feature'].tolist()
    if len(names) == 1:
        catalog.show_feature(ds, names[0], 'features')
    elif len(names) > 1:
        names = names[:20]
        try:
            z = np.array(corr(ds.name, tuple(names), catalog.version(ds)))
        except Exception as e:                              # user code, or a tick feature that is not computed yet
            st.info(str(e))
        else:
            f = ui.fig(160 + 28 * len(names), hover='closest')
            f.add_heatmap(z=z, x=names, y=names, zmin=-1, zmax=1, colorscale=ui.diverging(), text=np.round(z, 2), texttemplate='%{text}', showscale=False)
            f.update_yaxes(autorange='reversed')
            ui.chart('Do they say the same thing?', f, 'Rank correlation across the stocks of the same day.',
                     'Two features near +1 or −1 carry the same information. A linear model then splits the weight between them at random, and the importance of each one looks too small.')

with add:
    name = editor.bar(FOLDER, FEATURES, 'feature')
    if not name:
        st.info('No feature of your own yet. Press **New**.')
        st.stop()
    d, a, b = st.columns([1.2, 2.2, 1.5], gap='medium')
    job, ans = ui.JOBS.get(KEY), ui.job_answer(KEY)
    mine = job and job['args'][1] == name
    bad = next((c for c in (ans or {}).get('checks', []) if c['status'] == 'fail'), None) if mine else None
    with d:
        st.markdown('### 1 · What you can use')
        catalog.browser(ds, pages)
    with a:
        st.markdown('### 2 · The measurement')
        state = editor.edit(FOLDER, name, bad and bad['line'], bad['text'] if bad else '', height=520)
        editor.status(state)
    with b:
        st.markdown('### 3 · Test')
        x, y = st.columns(2)
        if x.button('Save', width='stretch', disabled=state['saved'], key='save_feature'):
            editor.save(FOLDER, name)
            ds.__dict__.pop('custom', None)
            st.rerun()
        if y.button('Test', type='primary', width='stretch', disabled=ui.job_running(KEY) or state['conflict'], key='test_feature'):
            editor.save(FOLDER, name)
            ds.__dict__.pop('custom', None)
            catalog.look.clear()
            ui.job_start(KEY, ['testfeature', name], ds.name)
            st.rerun()
        s = ui.job_view(KEY, f'Testing {job["args"][1]}' if job else '')
        if s == 'done' and mine:
            st.markdown('**No bug found.** You can use it in a strategy now.' if ans['ok'] else '**There is a bug.**')
            ui.checks([(c['status'], c['name'], c['text'] + (f' (line {c["line"]})' if c['line'] else '')) for c in ans['checks']], narrow=True)
        elif s == 'none':
            ui.checks([('todo', 'It runs', 'an error shows its line in the editor'), ('todo', 'No look at the future', 'computed again without the later data: the values must not change'),
                       ('todo', 'Something new', 'is it a copy of a feature that you have?')], narrow=True)
            st.markdown('''
**The parts of the file**
- `DESCRIPTION`, `GROUP`: for the list
- `WINDOWS`: one column per window
- `feature(d, window)`: the same functions as in a strategy

**With tick data**
- `SOURCE`: a *ticks* source of the page Data
- `daily(t)`: the ticks of one stock and one day → one number. The first Test reads all the files (about 1 minute for 100,000), then the numbers are stored
- `d['day']`: these numbers, inside `feature`
''')

'''Data: everything you can use, from when to when, and how to connect more.'''
import catalog
import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
import ui
from ui import P

from src.lab import sources

ds, pages = st.session_state['ds'], st.session_state['pages']
ui.caption('Your raw material. A <b>dataset</b> is a market that you can trade in this lab. A <b>table</b> and <b>ticks</b> are extra facts from other projects: '
           'they stay where they are, and you mix them into a feature.')
if msg := st.session_state.pop('connected', None):
    st.success(msg)

items = catalog.all_info()
own = set(ds.labels['ticker'].unique())
good = {n: (e, d) for n, (e, d) in items.items() if 'error' not in d}
for n, (e, d) in items.items():
    if 'error' in d:
        st.warning(f'**{n}** cannot be read. {d["error"]}')

# ----------------------------------------------------------------------------- the time line
KIND = {'dataset': ('dataset: you can trade it', 'blue'), 'table': ('table: one row per day', 'violet'), 'ticks': ('ticks: many rows inside a day', 'orange')}
order = sorted(good, key=lambda n: (list(KIND).index(good[n][0]['kind']), n != ds.name, n))
left, right = st.columns([3, 2], gap='large')
with left:
    f = ui.fig(90 + 38 * len(order), hover='closest')
    for kind, (label, color) in KIND.items():
        g = [n for n in order if good[n][0]['kind'] == kind]
        a = pd.to_datetime([good[n][1]['first'] for n in g])
        b = pd.to_datetime([good[n][1]['last'] for n in g])
        width = np.maximum((b - a).days, 60) * 86_400_000.0
        f.add_bar(y=g, base=a, x=width, orientation='h', name=label, marker_color=P[color], width=0.55,
                  customdata=[[str(x.date()), str(y.date()), len(good[n][1]['tickers'])] for x, y, n in zip(a, b, g)],
                  hovertemplate='%{y}: %{customdata[0]} to %{customdata[1]}, %{customdata[2]} stocks<extra></extra>')
    f.update_xaxes(type='date', range=['1998-01-01', str(max(pd.to_datetime([good[n][1]['last'] for n in order])).date())])
    f.update_yaxes(categoryorder='array', categoryarray=order[::-1], gridcolor='rgba(0,0,0,0)')
    f.update_layout(barmode='overlay')
    per = ds.periods
    f.add_vrect(x0=str(per['holdout_start']), x1=str(per['last']), fillcolor=P['mid'], opacity=0.55, line_width=0, layer='below',
                annotation_text='holdout', annotation_position='top left')
    ui.chart('What you have, and when', f, f'From 1998. Two sources can be mixed where their bars overlap. The shaded part is the locked holdout of {ds.name}.',
             'A feature made of ticks from 2004 to 2008 has values only in these years. A strategy that uses it is then tested on these years only: a short history, so a wide error.')
with right:
    t = pd.DataFrame([{'name': n, 'kind': good[n][0]['kind'], 'stocks': len(good[n][1]['tickers']), f'also in {ds.name}': len(own & set(good[n][1]['tickers'])),
                       'from': str(good[n][1]['first']), 'to': str(good[n][1]['last']), 'size': good[n][1]['size']} for n in order])
    st.markdown('### Select one to look inside')
    ev = st.dataframe(t, hide_index=True, width='stretch', on_select='rerun', selection_mode='single-row', key='data_table')
    ui.caption('"also in" counts the common tickers. The same ticker can be another company after some years: the page cannot know it.')

pick = order[ev.selection.rows[0]] if ev.selection.rows else ds.name
e, d = good[pick]


@st.cache_data(show_spinner='Reading ...')
def sample(name: str, entry: dict, stock: str, day: str):
    '''The rows of one stock (table) or of one stock and one day (ticks).'''
    if entry['kind'] == 'ticks':
        ix = sources.index(entry).filter(pl.col('date') == pl.lit(day).str.to_date())
        one = ix.filter(pl.col('ticker') == stock) if ix['ticker'].null_count() == 0 else ix
        if one.height == 0:
            return None
        x = sources.read_day(entry, one['path'][0])
        return (x.filter(pl.col('ticker') == stock).drop('ticker') if 'ticker' in x.columns else x).to_pandas()
    lf = sources.scan(entry)
    return (lf.filter(pl.col('ticker') == stock) if entry.get('ticker') else lf).sort('date').collect().to_pandas()


st.markdown(f'## {pick}')
ui.caption(ui.esc(e['about']) + f'<br><code>{ui.esc(e["files"])}</code>')
a, b = st.columns([3, 2], gap='large')
with a:
    x, y, z = st.columns(3)
    names = d['tickers'] or ['']
    stock = x.selectbox('Stock', names, index=names.index('AAPL') if 'AAPL' in names else names.index('IBM') if 'IBM' in names else 0, key=f'stock_{pick}') if d['tickers'] else ''
    day = ''
    if e['kind'] == 'ticks':
        ix = sources.index(e)                               # start on a day that has a file: the middle one of this stock
        has = ix.filter(ix['ticker'] == stock) if stock else ix
        mid = has['date'][len(has) // 2]
        day = str(y.date_input('Day', mid, min_value=d['first'], max_value=d['last'], key=f'day_{pick}'))
    num = [c for c, k in d['columns'].items() if c not in ('time', 'ticker') and (k.startswith(('Float', 'Int', 'UInt')))]
    col = z.selectbox('Column', num, index=num.index('close') if 'close' in num else 0, key=f'col_{pick}')
    try:
        s = sample(pick, e, stock, day)
    except Exception as ex:                                 # files of another project: any error is possible, shown
        s = None
        st.warning(f'{type(ex).__name__}: {ex}')
    if s is None or not len(s):
        st.info('No rows for this stock and day. Is it a weekend or a holiday?')
    else:
        q = s.iloc[::max(1, len(s) // 4000)]
        f = ui.fig(330)
        ui.line(f, q['time'] if 'time' in q else q['date'], q[col], col, 'blue', 1.4)
        ui.chart(f'{stock} {col}' + (f' on {day}' if day else ''), f, f'{len(s):,} rows.' + (' New York time.' if day else ''))
with b:
    st.markdown('### How to use it')
    if e['kind'] == 'dataset':
        st.markdown('It is chosen at the top right: then its columns are your features, ' + "`d['mom5']`" + '. From another dataset:')
    elif e['kind'] == 'ticks':
        st.markdown('In a **feature** file (page Features, New, *From tick data*). The lab calls `daily` for each stock and day, once, and stores the numbers:')
    else:
        st.markdown('In a feature or in a strategy. The lab takes the last value that was known at the close of each day:')
    st.code(catalog.snippet(pick, e, d), language='python')
    if e['kind'] == 'table':
        st.markdown(f"`only='TLT'` takes one series and gives it to every stock. Known {e.get('lag_days', 0)} day(s) after its date, valid for {e.get('max_age_days', 10)} days.")
    st.dataframe(pd.DataFrame([{'column': c, 'type': k} for c, k in d['columns'].items()]), hide_index=True, width='stretch', height=230)
if s is not None and len(s):
    with st.expander('The rows'):
        st.dataframe(s.head(500), hide_index=True, width='stretch')
        ui.caption('The first 500 rows.')

# ----------------------------------------------------------------------------- connect
st.markdown('## Connect another source')
ui.caption('A file or folder on this computer. Nothing is copied or changed. The entry is written in <b>config/sources.json</b>, and you can edit it there.')
kind = st.segmented_control('Kind', ['A table (one row per day)', 'Ticks (one file per day)'], default='A table (one row per day)', label_visibility='collapsed', key='new_kind') or 'A table (one row per day)'
ticks = kind.startswith('Ticks')
with st.form('connect', border=True):
    a, b = st.columns([1, 3])
    name = a.text_input('Name', placeholder='vix')
    files = b.text_input('Files', placeholder='~/data/trades/{ticker}/{date}.parquet' if ticks else '~/data/vix.csv',
                         help='.parquet or .csv.' + (' Write {date} and {ticker} where they are in the path, and {x} for a part that does not matter.' if ticks else ''))
    a, b, c, g = st.columns(4)
    if ticks:
        time_ = a.text_input('Time column', 'time', help='A date-time, or Excel days in GMT (Reuters)')
        columns = b.text_input('Columns to keep', placeholder='trade-price=price, trade-volume=volume', help='name in the file = short name for you. Empty: keep all')
        value = c.text_input('If each column is one stock: name of the values', placeholder='ret', help='Leave empty when a file is one stock')
        hours = g.checkbox('Only 09:30 to 16:00', True)
    else:
        date = a.text_input('Date column', 'date')
        ticker = b.text_input('Stock column', placeholder='ticker', help='Empty: one series for the whole market, e.g. an index or a rate')
        lag = c.number_input('Published after (days)', 0, 400, 0, help='Days between the date in the file and the day when you could read it. A wrong 0 here is a look at the future.')
        age = g.number_input('Valid for (days)', 1, 800, 10, help='10 for daily data, 45 for monthly, 130 for quarterly')
    about = st.text_input('What is it, and where does it come from?')
    if st.form_submit_button('Check and connect', type='primary'):
        if ticks:
            new = {'kind': 'ticks', 'about': about, 'files': files, 'time': time_}
            pairs = [x.split('=') for x in columns.split(',') if '=' in x]
            new |= {'columns': {k.strip(): v.strip() for k, v in pairs}} if pairs else {}
            new |= {'value': value} if value else {}
            new |= {'hours': ['09:30', '16:00']} if hours else {}
        else:
            new = {'kind': 'table', 'about': about, 'files': files, 'date': date, 'ticker': ticker or None, 'lag_days': int(lag), 'max_age_days': int(age)}
        try:
            r = sources.connect(name, new)
            st.session_state['connected'] = f'**{name}** is connected: {r["size"]}, {r["first"]} to {r["last"]}, {len(r["tickers"])} stocks.'
            st.rerun()
        except Exception as ex:                             # a wrong path, a broken file: a sentence, not a crash
            st.error(str(ex))

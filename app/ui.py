'''Shared by every page: colours, charts, numbers for people, and jobs that run in the background.'''
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from streamlit import config as st_config

from config.paths import ROOT

FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif'
# Light = Solarized Light, dark = Catppuccin Macchiato. The names (blue, orange ...) are roles, the values come from the two themes.
# The order of SERIES keeps neighbours apart for colour-blind people. good / bad are for verdicts, never for a series.
C = {'light': dict(bg='#FDF6E3', card='#EEE8D5', text='#073642', sub='#586E75', grid='#EEE8D5', line='#93A1A1', mid='#EEE8D5',
                   blue='#268BD2', orange='#CB4B16', aqua='#2AA198', yellow='#B58900', magenta='#D33682', green='#859900', violet='#6C71C4',
                   red='#DC322F', good='#5F6E00', warn='#8F6C00', bad='#C62825'),
     'dark': dict(bg='#24273A', card='#363A4F', text='#CAD3F5', sub='#A5ADCB', grid='#363A4F', line='#5B6078', mid='#494D64',
                  blue='#8AADF4', orange='#F5A97F', aqua='#8BD5CA', yellow='#EED49F', magenta='#F5BDE6', green='#A6DA95', violet='#C6A0F6',
                  red='#ED8796', good='#A6DA95', warn='#EED49F', bad='#ED8796')}
P = dict(C['light'])                     # the palette of the current theme, refilled by start() at every run
SERIES = ['blue', 'orange', 'violet', 'yellow', 'aqua', 'magenta', 'green', 'red']
ICON = {'todo': '○', 'pass': '✓', 'warn': '!', 'fail': '✕'}


def start() -> None:
    '''Theme + CSS. Called once at the top of every run by dashboard.py.
    shortcut: the theme options are server-wide, so two browser tabs share one theme. Fine for one user on localhost.'''
    st.session_state.setdefault('dark', st_config.get_option('theme.base') == 'dark')       # a page refresh keeps the theme
    mode = 'dark' if st.session_state['dark'] else 'light'
    P.clear()
    P.update(C[mode], mode=mode)
    if st_config.get_option('theme.base') != mode or st_config.get_option('theme.primaryColor') != P['blue']:
        for k, v in {'base': mode, 'primaryColor': P['blue'], 'backgroundColor': P['bg'], 'secondaryBackgroundColor': P['card'],
                     'textColor': P['text']}.items():
            st_config.set_option(f'theme.{k}', v)
        st.rerun()
    st.markdown(f'''<style>
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: {FONT}; }}
.block-container {{ padding: 4rem 1.6rem 2rem; max-width: none; }}
[class*="st-key-grid_"] > [data-testid="stHorizontalBlock"], [class*="st-key-grid_"] > div > [data-testid="stHorizontalBlock"] {{
  display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 1.4rem 1.6rem; align-items: start; }}
[class*="st-key-grid_"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
[class*="st-key-grid_"] > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ width: auto !important; min-width: 0 !important; flex: none !important; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stMetric"] {{ background: {P['card']}; border-radius: 18px; padding: 14px 18px; }}
[data-testid="stMetricLabel"] p {{ color: {P['sub']}; font-size: 0.85rem; }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.02em; font-size: 1.7rem; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 1.0rem; font-weight: 500; }}
.caption {{ color: {P['sub']}; font-size: 0.9rem; margin: -0.4rem 0 0.4rem 0; }}
.pill {{ display: inline-block; background: {P['card']}; border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; color: {P['text']};
         font-size: 0.85rem; font-weight: 400; letter-spacing: 0; }}
.checks {{ display: grid; gap: 6px; margin: 6px 0 14px; }}
.check {{ display: grid; grid-template-columns: 26px 200px 1fr; gap: 10px; align-items: baseline; background: {P['card']};
          border-radius: 12px; padding: 8px 14px; font-size: 0.92rem; color: {P['text']}; }}
.check.narrow {{ grid-template-columns: 22px 1fr; }}
.check.narrow span:last-child {{ grid-column: 2; }}
.check b.i {{ text-align: center; }}
.check .pass {{ color: {P['good']}; }} .check .warn {{ color: {P['warn']}; }} .check .fail {{ color: {P['bad']}; }}
.check span {{ color: {P['sub']}; }}
.track {{ display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 10px; margin: 2px 0 10px; }}
.step {{ border: 1px solid {P['grid'] if mode == 'light' else P['card']}; border-radius: 12px; padding: 9px 14px; color: {P['sub']}; font-size: 0.86rem; line-height: 1.4; }}
.step b {{ color: {P['text']}; font-size: 0.98rem; }} .step i {{ color: {P['sub']}; font-style: normal; font-size: 0.8rem; }}
.step.on {{ background: {P['card']}; border-color: {P['blue']}; box-shadow: inset 0 3px 0 {P['blue']}; }}
.step.on.book {{ border-color: {P['violet']}; box-shadow: inset 0 3px 0 {P['violet']}; }}
.words {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin: 4px 0 10px; }}
.word {{ background: {P['card']}; border-radius: 12px; padding: 10px 14px; font-size: 0.86rem; line-height: 1.4; color: {P['text']}; }}
.word b {{ display: block; font-size: 1rem; }} .word code {{ font-size: 0.76rem; color: {P['sub']}; background: none; padding: 0; }}
.word.later {{ background: none; border: 1px dashed {P['line']}; color: {P['sub']}; }}
h1 {{ font-weight: 700; letter-spacing: -0.03em; }}
h2, h3 {{ font-weight: 600; letter-spacing: -0.01em; }}
h3 {{ margin-top: 0.4rem; font-size: 1.25rem; }}
</style>''', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- text
def fmt(x, kind='num') -> str:
    '''Numbers for people: 2.29, 11.6%, +1.9%, +0.031, 100 M$. Missing: —.'''
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '—'
    if kind == 'usd':
        return f'{x / 1e9:g} B$' if x >= 1e9 else f'{x / 1e6:g} M$'
    return {'pct': f'{x:.1%}', 'spct': f'{x:+.1%}', 'ic': f'{x:+.3f}', 'snum': f'{x:+.2f}', 'p': '< 0.001' if x < 0.001 else f'{x:.3f}'}.get(kind, f'{x:.2f}')


def caption(text: str) -> None:
    st.markdown(f'<div class="caption">{text}</div>', unsafe_allow_html=True)


def pills(*texts) -> None:
    st.markdown(''.join(f'<span class="pill">{t}</span>' for t in texts if t), unsafe_allow_html=True)


def esc(t) -> str:
    return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def checks(rows: list, narrow: bool = False) -> None:
    '''[(status, title, text)] as a list with an icon and a word, so colour is never the only sign.'''
    n = ' narrow' if narrow else ''
    st.markdown('<div class="checks">' + ''.join(
        f'<div class="check{n}"><b class="i {s}" title="{s}">{ICON[s]}</b><div>{esc(t)}</div><span>{esc(x)}</span></div>' for s, t, x in rows)
        + '</div>', unsafe_allow_html=True)


def score_line(rows: list) -> str:
    n = {k: sum(r[0] == k for r in rows) for k in ICON}
    return f'{n["pass"]} of {len(rows)} checks passed' + (f', {n["fail"]} failed' if n['fail'] else '') + (f', {n["warn"]} to look at' if n['warn'] else '')


# ----------------------------------------------------------------------------- charts
def fig(height: int = 300, y: "str | None" = None, x: "str | None" = None, xt: str = '', yt: str = '', hover: str = 'x unified') -> go.Figure:
    '''An empty figure with the style of the app. y, x: number formats of the axes.'''
    f = go.Figure()
    f.update_layout(height=height, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family=FONT, size=13, color=P['text']), hovermode=hover, bargap=0.25, barcornerradius=4,
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, bgcolor='rgba(0,0,0,0)'))
    f.update_xaxes(showgrid=False, linecolor=P['line'], ticks='', tickformat=x, title=xt or None, zeroline=False)
    f.update_yaxes(gridcolor=P['grid'], zerolinecolor=P['line'], linecolor='rgba(0,0,0,0)', tickformat=y, title=yt or None)
    return f


def corr_fig(c, names: list) -> go.Figure:
    '''A correlation matrix. Rows have the names, columns only the numbers, so long names fit in a narrow column.'''
    k = [str(i + 1) for i in range(len(names))]
    f = fig(80 + 40 * len(names), hover='closest')
    f.add_heatmap(z=c, x=k, y=[f'{t}  {i}' for i, t in zip(k, names)], zmin=-1, zmax=1, colorscale=diverging(), text=[[f'{v:.2f}' for v in r] for r in c], texttemplate='%{text}', showscale=False,
                  hovertemplate='%{y} and %{x}: %{z:.2f}<extra></extra>')
    f.update_xaxes(side='top', type='category')
    f.update_yaxes(autorange='reversed')
    return f


def line(f, x, y, name, color='blue', width=2.0, dash=None, **k):
    f.add_scatter(x=x, y=y, name=name, mode=k.pop('mode', 'lines'), line=dict(color=P[color], width=width, dash=dash), **k)
    return f


def zero(f, x=None):
    f.add_hline(y=0, line=dict(color=P['sub'], width=1)) if x is None else f.add_vline(x=x, line=dict(color=P['sub'], width=1))
    return f


def rgba(name: str, a: float) -> str:
    h = P[name].lstrip('#')
    return f'rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},{a})'


def diverging():
    '''Orange = wrong way, grey = nothing, blue = works.'''
    return [[0, P['orange']], [0.5, P['mid']], [1, P['blue']]]


def chart(title: str, f, text: str, why: str = '', key: "str | None" = None) -> None:
    '''Title, figure, one line that says what it shows, and a fold with how to read it.'''
    st.markdown(f'### {title}')
    if len(f.data) and f.data[0].x is not None and len(f.data[0].x) and all(isinstance(v, str) and len(v) == 4 and v.isdigit() for v in f.data[0].x):
        f.update_xaxes(type='category')                      # years are names, not numbers: no tick at 2,019.5
    st.plotly_chart(f, width='stretch', config={'displayModeBar': False}, key=key)
    caption(text)
    if why:
        with st.expander('How to read it'):
            st.markdown(why)


def grid(n: int, key: str):
    '''n cells that fill the window: 2 per row on a laptop, 3 to 5 on a large screen. Use: g = grid(4, 'x'); with next(g): ...'''
    return iter(st.container(key=f'grid_{key}').columns(n))


def growth(series: dict, title: str, text: str, why: str = '', key: str = '', height: int = 340, same_risk: bool = False, split=None) -> None:
    '''
    100 $ over time, for {name: daily net returns} or {name: (returns, colour)}. LOG axis: the same height is the same
    percentage, everywhere. A compounded line on a normal axis always bends up at the end, also when the strategy does not get better.
    split: a date. The line changes colour there (the holdout).
    '''
    st.markdown(f'### {title}')
    pick = st.segmented_control('Scale', ['As traded', 'Same risk'], default='Same risk' if same_risk else 'As traded', key=f'{key}_scale', label_visibility='collapsed',
                                help='As traded: the real result. Same risk: each line is scaled to 10% volatility, so only the quality counts (steeper = higher Sharpe). It is for comparing, not a return you could have had: the leverage limit is ignored.') or 'As traded'
    f, lo, hi = fig(height, hover='x unified'), 100.0, 100.0
    for i, (name, v) in enumerate(series.items()):
        r, color = v if isinstance(v, tuple) else (v, SERIES[i % len(SERIES)])
        r = r.fillna(0.0)
        if pick == 'Same risk' and r.std() > 0:
            r = r * 0.10 / (r.std() * np.sqrt(252))
        w = 100 * (1 + r).cumprod()
        yearly = (w.iloc[-1] / 100) ** (252 / len(w)) - 1
        lo, hi = min(lo, w.min()), max(hi, w.max())
        cut = len(w) if split is None else int((w.index < split).sum())
        line(f, w.index[:cut], w.iloc[:cut], f'{name}  {yearly:+.1%} a year', color, 2.2 if i == 0 else 1.6, hovertemplate='%{y:.1f} $')
        if cut < len(w):
            line(f, w.index[cut:], w.iloc[cut:], 'holdout', 'orange', 2.2, hovertemplate='%{y:.1f} $')
    log_axis(f, lo, hi)
    st.plotly_chart(f, width='stretch', config={'displayModeBar': False}, key=f'{key}_growth')
    caption(text + ' Log axis: the same height is the same percentage.')
    if why:
        with st.expander('How to read it'):
            st.markdown('A **straight line** is a constant growth rate. The slope is the return per year (in the legend). ' + why)


def log_axis(f, lo: float, hi: float) -> None:
    '''Log axis for a wealth that starts at 100, with ticks that a person would choose.'''
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 5000, 1e4, 1e5):
        t = np.arange(np.floor(lo / step), np.ceil(hi / step) + 1) * step
        if len(t) <= 7:
            break
    if hi / lo > 6:                                          # a wide range: 1, 2, 5, 10 ... are even on a log axis
        t = np.array([a * 10.0 ** k for k in range(-2, 9) for a in (1, 2, 5)])
        t = t[(t >= lo * 0.5) & (t <= hi * 2)]
    t = t[t > 0]
    pad = max(1.01, (hi / lo) ** 0.05)
    f.update_yaxes(type='log', tickvals=t, ticktext=[f'{v:,.0f} $' for v in t], range=[np.log10(lo / pad), np.log10(hi * pad)])
    f.add_hline(y=100, line=dict(color=P['sub'], width=1, dash='dot'))


# ----------------------------------------------------------------------------- where am I, and what do the words mean
TRACKS = {'strategy': [('Write', 'design', 'You: one idea as a Python function', 'one file in strategies/'),
                       ('Test', 'design', 'The lab looks for bugs. No performance is shown', 'free, as often as you like'),
                       ('Evaluate', 'design', 'The lab measures prediction, money and luck', 'counts as 1 trial'),
                       ('Read the report', 'strategy', 'You decide: stop, change the idea, or keep it', 'one strategy, alone')],
          'book': [('Choose the members', 'build', 'You: which evaluated strategies?', 'the code does not change any more'),
                   ('Set the shares', 'build', 'You: how much of the risk for each one', 'no Sharpe is shown yet'),
                   ('Build', 'build', 'The lab adds the positions and backtests the sum', 'counts as 1 trial'),
                   ('Read the book', 'books', 'One portfolio: risk, costs, who brings what', 'all strategies together'),
                   ('Add or refuse', 'addvalue', 'A new strategy: is the book better with it?', 'counts as 1 trial')]}


def track(name: str, now: tuple) -> None:
    '''The steps of the strategy path or of the book path. now: the numbers of the steps on this page.'''
    st.markdown('<div class="track">' + ''.join(
        f'<div class="step {name} {"on" if k in now else ""}"><b>{k} · {t}</b><br>{x}<br><i>{y}</i></div>' for k, (t, _, x, y) in enumerate(TRACKS[name], 1))
        + '</div>', unsafe_allow_html=True)


WORDS = [('Data source', 'Facts in files, anywhere on this computer: prices, ticks, another project.', 'config/sources.json'),
         ('Dataset', 'The stocks that you trade, with clean daily prices. You choose ONE at the top right.', 'data/clean/.../SP500'),
         ('Feature', 'A measurement: one number per stock and day. It has no opinion. Example: volatility.', "d['vol20']"),
         ('Signal', 'An opinion made of features: high = buy, low = sell. Still no money.', 'def signal(d)'),
         ('Strategy', 'A signal with a reason, turned into positions with fixed risk rules and costs. So it has a P&L.', 'strategies/my_idea.py'),
         ('Evaluation', 'The report of one version of one strategy. New code or new settings = a new evaluation.', 'lab/evaluations/'),
         ('Book', 'A portfolio of strategies. Book and portfolio are the same thing: this app says book.', 'lab/books/core')]


def words() -> None:
    st.markdown('<div class="words">' + ''.join(f'<div class="word"><b>{k + 1} · {esc(t)}</b>{esc(x)}<br><code>{esc(c)}</code></div>' for k, (t, x, c) in enumerate(WORDS))
                + '<div class="word later"><b>8 · Paper trading</b>The final book on live prices, without money. Not built yet.</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- jobs
# The lab runs in its own process. An endless loop in a strategy, or a crash, cannot freeze or kill the app.
JOBS = {}                                # {key: job}. Module level: it lives as long as the server, not as long as a page


def job_start(key: str, args: list, dataset: str) -> None:
    folder = ROOT / 'tmp' / 'lab_jobs'
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f'{int(time.time() * 1000)}_{args[0]}'
    log, out = stem.with_suffix('.log'), stem.with_suffix('.json')
    cmd = [sys.executable, '-u', '-m', 'src.lab.cli', *args, '--dataset', dataset, '--out', str(out)]
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, 'PYTHONPATH': str(ROOT)})
    JOBS[key] = {'p': p, 'log': log, 'out': out, 't': time.time(), 'args': args, 'dataset': dataset, 'seen': False}


def job_running(key: str) -> bool:
    j = JOBS.get(key)
    return bool(j) and j['p'].poll() is None


def job_stop(key: str) -> None:
    if job_running(key):
        os.killpg(JOBS[key]['p'].pid, signal.SIGTERM)       # our own process group: the job and its workers only


def job_answer(key: str):
    '''The JSON answer of a finished job, or None.'''
    j = JOBS.get(key)
    return json.loads(j['out'].read_text()) if j and not job_running(key) and j['out'].exists() else None


def job_view(key: str, wait_text: str) -> str:
    '''Shows a running or failed job. Returns 'none', 'running', 'failed' or 'done'. When a job ends, the page reruns once.'''
    j = JOBS.get(key)
    if not j:
        return 'none'
    if job_running(key):
        @st.fragment(run_every=1.0)
        def live():
            if not job_running(key):
                st.rerun()
            with st.container(border=True):
                a, b = st.columns([5, 1], vertical_alignment='center')
                a.markdown(f'**{wait_text}** · {time.time() - j["t"]:.0f} s')
                b.button('Stop', key=f'stop_{key}', on_click=job_stop, args=(key,))
                step = re.findall(r'^\[(\d+)/(\d+)\] (.+)$', Path(j['log']).read_text(), re.M)
                if step:
                    k, m, what = step[-1]
                    st.progress((int(k) - 0.5) / int(m), text=f'Step {k} of {m}: {what}')
                st.code('\n'.join(Path(j['log']).read_text().splitlines()[-9:]) or 'starting ...', language=None)
        live()
        return 'running'
    if j['p'].returncode != 0:
        text = Path(j['log']).read_text().strip().splitlines()
        stop = [t for t in text if t.startswith('STOP: ')]
        if j['p'].returncode < 0:
            st.warning('Stopped.')
        else:
            st.error(stop[-1][6:] if stop else (text[-1] if text else 'The job failed without a message.'))
            if not stop:
                with st.expander('Full message'):
                    st.code('\n'.join(text[-40:]), language=None)
        return 'failed'
    return 'done'

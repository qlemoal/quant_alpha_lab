'''Shared by every page: colours, charts, numbers for people, and jobs that run in the background.'''
import json
import os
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
# Series colours: a fixed order that stays readable for colour-blind people. good / bad are for verdicts, never for a series.
C = {'light': dict(bg='#FFFFFF', card='#F5F5F7', text='#1D1D1F', sub='#6E6E73', grid='#EDEDF0', line='#D2D2D7', mid='#EFEFEF',
                   blue='#257DE0', orange='#F47230', aqua='#00B894', yellow='#F2A600', magenta='#EE7FAC', green='#008A17', violet='#6A4CE2',
                   red='#EC4647', good='#0A8F1E', warn='#B57A00', bad='#DC3C3D'),
     'dark': dict(bg='#000000', card='#1C1C1E', text='#F5F5F7', sub='#98989D', grid='#2C2C2E', line='#3A3A3C', mid='#383838',
                  blue='#338CED', orange='#E76624', aqua='#00A888', yellow='#D28E05', magenta='#E24D8B', green='#0AAC23', violet='#9887EF',
                  red='#EB6263', good='#0AAC23', warn='#FBB315', bad='#FF5F5F')}
P = dict(C['light'])                     # the palette of the current theme, refilled by start() at every run
SERIES = ['blue', 'orange', 'aqua', 'yellow', 'magenta', 'violet']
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
.block-container {{ padding-top: 4.2rem; max-width: 1440px; }}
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

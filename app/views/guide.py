'''Guide: app/guide.html, one section at a time, in the colours of the theme. Plus the map of the pipeline.'''
import re

import streamlit as st
import ui
from ui import P

from config.paths import ROOT

text = (ROOT / 'app' / 'guide.html').read_text()
parts = dict(zip(re.findall(r'<!-- SECTION (.+?) -->', text), re.split(r'<!-- SECTION .+? -->', text)[1:]))
pick = st.segmented_control('Section', list(parts) + ['The pipeline'], default='The path', label_visibility='collapsed') or 'The path'

dark = P['mode'] == 'dark'
hues = (dict(data='#4F93E0', sig='#A284EA', sel='#F0705F', comb='#C98A22', risk='#3FA873', bt='#35A0B8', trap='#FF7B6E') if dark else
        dict(data='#2f6db5', sig='#7a4fc0', sel='#c0392b', comb='#b7791f', risk='#2f855a', bt='#1f7a8c', trap='#b42318'))
CSS = f'''<style>
* {{ box-sizing:border-box; }} body {{ margin:0; background:{P["bg"]}; }}
.guide {{ {";".join(f"--g-{k}:{v}" for k, v in hues.items())}; max-width:1060px; margin:0 auto; color:{P["text"]}; font:15px/1.5 {ui.FONT}; }}
.guide h2 {{ font-size:20px; margin:34px 0 10px; padding:0 0 6px; border-bottom:2px solid {P["text"]}; }}
.guide .goal {{ background:{"#1C1C1E" if dark else "#1d2430"}; color:#fff; border-radius:12px; padding:16px 20px; font-size:17px; margin-top:6px; }}
.guide .goal b {{ color:#ffd479; }}
.guide pre, .guide code {{ font-family:"SF Mono", Menlo, Consolas, monospace; font-size:12.5px; color:{P["text"]}; background:{P["card"]}; }}
.guide pre {{ margin:8px 0; border:1px solid {P["line"]}; border-radius:8px; padding:9px 12px; overflow-x:auto; line-height:1.4; white-space:pre; }}
.guide code {{ padding:1px 5px; border-radius:4px; }}
.guide .card {{ border:1px solid {P["line"]}; border-radius:12px; padding:14px 18px; }}
.guide .note, .guide .mute {{ color:{P["sub"]}; }} .guide .note {{ font-size:13px; }}
.guide .stage {{ display:grid; grid-template-columns:86px minmax(0,1fr) 220px; border:1px solid {P["line"]}; border-radius:12px; overflow:hidden; }}
.guide .num {{ background:var(--c); color:#fff; font-weight:700; font-size:22px; display:flex; flex-direction:column; align-items:center; justify-content:center; }}
.guide .num small {{ font-size:11px; font-weight:500; }}
.guide .body {{ padding:12px 16px; min-width:0; }} .guide .body h3 {{ margin:0; padding:0; font-size:16px; }}
.guide .q {{ color:var(--c); font-weight:600; margin:0 0 6px; }}
.guide .guard {{ border-left:1px solid {P["line"]}; background:{"#241514" if dark else "#fff5f4"}; padding:12px; font-size:13px; }}
.guide .guard b {{ color:var(--g-trap); display:block; font-size:11px; letter-spacing:.06em; text-transform:uppercase; margin-bottom:3px; }}
.guide .out {{ margin-top:10px; color:{P["sub"]}; font-size:12px; }} .guide .guard .out b {{ color:{P["sub"]}; }}
.guide .arrow {{ text-align:center; color:{P["sub"]}; font-size:13px; height:34px; line-height:34px; position:relative; }}
.guide .arrow:before {{ content:""; position:absolute; left:50%; top:0; bottom:0; border-left:2px solid {P["line"]}; }}
.guide .arrow span {{ position:relative; background:{P["bg"]}; padding:0 8px; }}
.guide .deep {{ margin:14px 0 0 30px; border:1px dashed var(--c); border-radius:12px; padding:12px 16px; }}
.guide h4 {{ margin:0 0 6px; padding:0; font-size:15px; }} .guide .deep h4 {{ color:var(--c); }}
.guide ol.steps {{ margin:4px 0 0; padding-left:20px; }} .guide ol.steps li {{ margin:2px 0; font-size:15px; }}
.guide .two {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.guide table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
.guide td, .guide th {{ border:1px solid {P["line"]}; padding:6px 9px; text-align:left; vertical-align:top; color:{P["text"]}; }} .guide th {{ background:{P["card"]}; }}
.guide svg text {{ font-family:{ui.FONT}; }} .guide svg .ink, .guide svg .ink text {{ fill:{P["text"]}; }} .guide svg .mute, .guide svg .mute text {{ fill:{P["sub"]}; }}
.guide svg .box {{ fill:{P["card"]}; stroke:{P["sub"]}; }}
@media (max-width:900px) {{ .guide .stage {{ grid-template-columns:70px minmax(0,1fr); }} .guide .guard {{ grid-column:1 / -1; border-left:none; border-top:1px solid {P["line"]}; }}
  .guide .two {{ grid-template-columns:1fr; }} .guide .deep {{ margin-left:0; }} }}
</style>'''
if pick in parts:
    # an iframe and not st.html: st.html removes the SVG drawings
    st.iframe(f'<!DOCTYPE html><meta charset="utf-8">{CSS}<div class="guide">{parts[pick]}</div>', height='content')
else:
    ui.caption('The whole pipeline on one page (docs/project_map.html): the stages 01 to 09 that the app is built on. It always has a light background.')
    st.iframe(ROOT / 'docs' / 'project_map.html', height=900)

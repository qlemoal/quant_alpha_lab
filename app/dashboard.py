'''
quant alpha lab: the app.

    streamlit run app/dashboard.py

    Home  ->  Design  ->  Strategy  ->  Portfolio          Features · Pipeline runs · Guide
    all       write,      all the       does it help
    results   test        statistics    a book?

The pages only show. The work is done by src/lab/ (python -m src.lab.cli ...), in its own process.
Nothing here downloads or cleans data: that is done before, by hand, with stages 01 to 03.
'''
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / 'app')):
    if p not in sys.path:
        sys.path.insert(0, p)
import ui  # noqa: E402
from src.lab import ledger  # noqa: E402
from src.lab.dataset import Dataset, datasets  # noqa: E402

st.set_page_config(page_title='quant alpha lab', layout='wide', page_icon='α')

V = Path(__file__).parent / 'views'
PAGES = {k: st.Page(V / f'{k}.py', title=t, default=k == 'home') for k, t in
         (('home', 'Home'), ('design', 'Design'), ('strategy', 'Strategy'), ('portfolio', 'Portfolio'), ('features', 'Features'),
          ('runs', 'Pipeline runs'), ('guide', 'Guide'))}
page = st.navigation(list(PAGES.values()), position='top')
ui.start()                               # after st.navigation: a theme change restarts the run, and the address must be known by then
st.session_state['pages'] = PAGES

sets = list(datasets())
if not sets:
    st.error('No dataset yet. Run the stages 01, 02 and 03 in a terminal first (see the docs folder).')
    st.stop()


@st.cache_resource(max_entries=3)
def load(name: str, stamp: float) -> Dataset:
    return Dataset(name)


a, b, c, d = st.columns([3.2, 1.7, 3, 0.9], vertical_alignment='bottom')
a.title(page.title)
name = b.selectbox('Dataset', sets, index=sets.index('SYNTH_NL') if 'SYNTH_NL' in sets else 0, key='dataset')
ds = load(name, datasets()[name].joinpath('features', 'features.parquet').stat().st_mtime)
n = ledger.count(ds.lab, ds.runs)
st.session_state['ds'], st.session_state['count'] = ds, n
c.markdown(f'<span class="pill" title="Every idea, every GRID value, every mix. The p-values are corrected for this number.">{n["trials"]} trials</span>'
           f'<span class="pill" title="Each look at the last 3 years makes the next holdout range wider.">{n["looks"]} holdout looks</span>',
           unsafe_allow_html=True)
d.toggle('Dark', key='dark')
page.run()

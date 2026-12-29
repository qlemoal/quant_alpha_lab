'''
quant alpha lab: the app.

    streamlit run app/dashboard.py

    Home     what you have, what the words mean
    Data     Data sources · Features                        the raw material
    Strategy Design · Report                                one idea at a time, alone
    Book     My books · Build a book · Add a strategy       many strategies, one portfolio
    More     Guide · Pipeline runs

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
MENU = {'': [('home', 'Home')],
        'Data': [('data', 'Data sources'), ('features', 'Features')],
        'Strategy': [('design', 'Design a strategy'), ('strategy', 'Strategy report')],
        'Book': [('books', 'My books'), ('build', 'Build a book'), ('addvalue', 'Add a strategy to a book')],
        'More': [('guide', 'Guide'), ('runs', 'Pipeline runs')]}
PAGES = {k: st.Page(V / f'{k}.py', title=t, default=k == 'home') for m in MENU.values() for k, t in m}
page = st.navigation({g: [PAGES[k] for k, _ in m] for g, m in MENU.items()}, position='top')
ui.start()                               # after st.navigation: a theme change restarts the run, and the address must be known by then
st.session_state['pages'] = PAGES

sets = list(datasets())
if not sets:
    st.error('No dataset yet. Run the stages 01, 02 and 03 in a terminal first (see the docs folder).')
    st.stop()


@st.cache_resource(max_entries=3)
def load(name: str, stamp: float) -> Dataset:
    return Dataset(name)


a, c, b, d = st.columns([5, 2.4, 1.7, 0.7], vertical_alignment='bottom')
a.title(page.title)
name = b.selectbox('Dataset (the stocks you trade)', sets, index=sets.index('SYNTH_NL') if 'SYNTH_NL' in sets else 0, key='dataset',
                   help='Strategies, books and trials are kept for each dataset. The files of strategies/ and custom_features/ are common to all.')
ds = load(name, datasets()[name].joinpath('features', 'features.parquet').stat().st_mtime)
n = ledger.count(ds.lab, ds.runs)
st.session_state['ds'], st.session_state['count'] = ds, n
c.markdown(f'<span class="pill" title="Every idea, every GRID value, every mix that you evaluated on this dataset. The p-values are corrected for this number.">{n["trials"]} trials so far</span>'
           f'<span class="pill" title="Each look at the last 3 years makes the next holdout range wider.">{n["looks"]} holdout looks</span>',
           unsafe_allow_html=True)
d.toggle('Dark', key='dark')
page.run()

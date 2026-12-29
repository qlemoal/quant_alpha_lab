'''Every page of the app opens without an error, on an empty lab. The browser is not needed.'''
import pytest
from streamlit.testing.v1 import AppTest

from config.paths import ROOT
from src.lab.dataset import datasets


@pytest.mark.filterwarnings('error::pytest.PytestUnhandledThreadExceptionWarning')    # a crash of polars kills the page without a message
@pytest.mark.skipif('SYNTH_NL' not in datasets(), reason='needs the dataset SYNTH_NL')
def test_every_page_opens(tmp_path, monkeypatch):
    monkeypatch.setenv('QAL_LAB_DIR', str(tmp_path))            # never the real ledger
    at = AppTest.from_file(str(ROOT / 'app' / 'dashboard.py'), default_timeout=60).run()
    for page in ('home', 'data', 'features', 'design', 'strategy', 'books', 'build', 'addvalue', 'runs', 'guide'):
        at.switch_page(f'views/{page}.py').run()
        assert not at.exception, (page, at.exception[0].message)

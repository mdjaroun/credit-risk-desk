"""Smoke test of the Streamlit script using a stub ``streamlit`` module.

This is NOT a substitute for opening the app in a browser: it only checks that the script imports,
that every page runs end-to-end and that no name or attribute errors occur.
"""

import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from credit import config

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not trained")


class _Ctx:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


def _make_stub(submitted: bool, page: str, preset: str):
    st = types.ModuleType("streamlit")
    ctx = lambda *a, **k: _Ctx(st)  # noqa: E731
    st.cache_resource = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    st.columns = lambda spec, **k: [_Ctx(st) for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs = lambda labels: [_Ctx(st) for _ in labels]
    st.form = ctx
    st.expander = ctx
    st.form_submit_button = lambda *a, **k: submitted
    st.number_input = lambda label, lo, hi, val, **k: val
    st.selectbox = lambda label, options, index=0, **k: preset if label == "Start from" else options[index]
    st.sidebar = MagicMock()
    st.sidebar.radio = lambda label, options, **k: page
    for name in ["set_page_config", "markdown", "title", "caption", "subheader", "metric", "dataframe",
                 "image", "pyplot", "success", "info", "warning", "error", "write"]:
        setattr(st, name, MagicMock())
    return st


@pytest.mark.parametrize("page,submitted,preset", [
    ("Portfolio overview", False, ""), ("Model performance", False, ""), ("Fairness and stability", False, ""),
    ("About", False, ""), ("Score an applicant", False, "Blank profile"), ("Score an applicant", True, "Blank profile"),
    ("Score an applicant", True, "A real client the policy declines"),
])
def test_pages_run(monkeypatch, page, submitted, preset):
    stub = _make_stub(submitted, page, preset)
    monkeypatch.setitem(sys.modules, "streamlit", stub)
    runpy.run_path(str(APP), run_name="__main__")
    stub.error.assert_not_called()
    if page == "Score an applicant" and submitted:
        assert stub.pyplot.call_count >= 1

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.parametrize("page", ["overview", "segments", "risk", "ask", "your_data"])
def test_page_renders(page):
    at = AppTest.from_string(f"""
import streamlit as st, runpy
real = st.navigation
class P:
    def run(self): pass
st.navigation = lambda pages: P()
try:
    ns = runpy.run_path({APP!r})
finally:
    st.navigation = real
ns[{page!r}]()
""", default_timeout=90)
    at.run()
    assert not at.exception
    assert at.title

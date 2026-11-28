"""HearSight — dashboard & demo real-time captioning Bahasa Indonesia.

Jalankan:  streamlit run app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="HearSight", page_icon="🎧", layout="wide", initial_sidebar_state="expanded")

from hearsight.theme import inject_css  # noqa: E402

inject_css()
try:
    st.logo(str(ROOT / "assets" / "logo.svg"), size="large")
except Exception:  # versi Streamlit lama tanpa parameter size
    pass

pages = [
    st.Page("views/home.py", title="Beranda", icon=":material/graphic_eq:", default=True),
    st.Page("views/live.py", title="Live Demo", icon=":material/mic:"),
    st.Page("views/experiments.py", title="Eksperimen", icon=":material/query_stats:"),
    st.Page("views/errors.py", title="Analisis Error", icon=":material/spellcheck:"),
    st.Page("views/dataset.py", title="Data & Training", icon=":material/dataset:"),
    st.Page("views/about.py", title="Tentang", icon=":material/info:"),
]
st.navigation(pages).run()

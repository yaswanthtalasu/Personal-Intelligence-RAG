"""Dedicated Streamlit entry point for Personal Intelligence RAG (Phase 9)."""

from __future__ import annotations

import streamlit as st

from src.ui.app import run_app

st.set_page_config(
    page_title="Personal Intelligence RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

run_app()

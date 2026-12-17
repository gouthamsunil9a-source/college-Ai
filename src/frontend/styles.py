"""Load the custom application stylesheet and selected color scheme."""

from pathlib import Path

import streamlit as st

STYLESHEET = Path(__file__).parent / "styles" / "main.css"


def apply_styles(theme: str) -> None:
    """Apply the shared CSS and resolve the system/light theme selectors."""
    css = STYLESHEET.read_text(encoding="utf-8")
    if theme == "Light":
        css = css.replace(':root[data-theme="light"]', ":root")
    elif theme == "System":
        css = css.replace(':root[data-theme="system"]', ":root")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

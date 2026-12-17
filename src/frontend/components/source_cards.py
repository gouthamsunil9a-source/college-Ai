"""Expandable answer citations with locally downloadable source PDFs."""

from pathlib import Path
import re
from typing import Any

import streamlit as st


def render_source_cards(
    sources: list[dict[str, Any]],
    pdf_directory: Path,
    key_prefix: str,
) -> None:
    """Show citations and extracted snippets without inventing source metadata."""
    if not sources:
        return
    st.markdown('<div class="section-heading">Sources used</div>', unsafe_allow_html=True)
    root = pdf_directory.resolve()
    for source in sources:
        tag = str(source.get("tag", ""))
        filename = str(source.get("source", "Unknown PDF"))
        page = int(source.get("page", 0))
        page_label = f"Page {page}" if page > 0 else "Page unavailable"
        safe_label = _plain_label(f"{tag}  ·  {filename}  ·  {page_label}")
        with st.expander(safe_label):
            snippet = str(source.get("snippet", "")).strip()
            if snippet:
                st.text(snippet)
            source_path = str(source.get("source_path", filename))
            pdf_path = (root / source_path).resolve()
            try:
                pdf_path.relative_to(root)
            except ValueError:
                continue
            if pdf_path.is_file():
                st.download_button(
                    "Download source PDF",
                    data=pdf_path.read_bytes(),
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    key=f"{key_prefix}_{tag}_download",
                    help=f"Open the downloaded PDF at {page_label}.",
                )


def _plain_label(value: str) -> str:
    return re.sub(r"([`*_{}\[\]()#+.!>\\-])", r"\\\1", value)

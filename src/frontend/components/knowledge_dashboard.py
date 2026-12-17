"""Knowledge-base health, model, and indexing overview."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from src.application import RAGApplication


def render_knowledge_dashboard(application: RAGApplication) -> None:
    """Render collection-level metrics and active local model configuration."""
    settings = application.settings
    stats = application.knowledge_stats()
    documents = application.list_documents()
    st.title("Knowledge base")
    st.markdown(
        '<p class="page-subtitle">A clear view of what CollegeAI can search.</p>',
        unsafe_allow_html=True,
    )

    metrics = st.columns(4, gap="medium")
    metrics[0].metric("PDF documents", len(documents))
    metrics[1].metric("Pages processed", stats.page_count)
    metrics[2].metric("Indexed chunks", stats.chunk_count)
    metrics[3].metric(
        "Database status",
        "Connected" if application.store is not None else "Empty",
        delta=settings.vector_store.upper(),
        delta_color="off",
    )

    st.markdown("### Active configuration")
    left_column, right_column = st.columns(2, gap="large")
    with left_column:
        with st.container(border=True):
            st.markdown("**Vector database**")
            st.markdown(f"`{settings.vector_store.upper()}`")
            st.caption(str(stats.database_path))
            st.markdown("**Embedding model**")
            st.markdown(f"`{settings.embedding_model}`")
    with right_column:
        with st.container(border=True):
            st.markdown("**Answer model**")
            st.markdown(f"`{settings.llm_model}`")
            st.caption(f"Ollama · {settings.ollama_base_url}")
            st.markdown("**Last indexing activity**")
            st.markdown(
                _format_timestamp(stats.last_indexed_at)
                if stats.last_indexed_at
                else "Not indexed yet"
            )

    if not documents:
        st.info("Upload your first college PDF to start building this knowledge base.")
    elif stats.chunk_count == 0:
        st.warning(
            "PDFs are present, but no chunks are indexed in this database. "
            "Check document status or select the database used during indexing."
        )


def _format_timestamp(value: str) -> str:
    from datetime import datetime

    try:
        timestamp = datetime.fromisoformat(value).astimezone()
    except ValueError:
        return value
    return timestamp.strftime("%b %d, %Y · %I:%M %p")

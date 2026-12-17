"""Supported model, retrieval, vector-store, appearance, and memory settings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import streamlit as st

from src.pdf_loader import PDFProcessingError
from src.vector_store import VectorStoreError

if TYPE_CHECKING:
    from src.application import RAGApplication
    from src.config import Settings


def render_settings(
    application: RAGApplication,
    defaults: Settings,
    on_clear_history: Callable[[], None],
) -> None:
    """Render configuration controls that map to supported backend settings."""
    st.title("Settings")
    st.markdown(
        '<p class="page-subtitle">Tune the local models and retrieval behavior.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("### AI configuration")
    model_column, temperature_column = st.columns(2)
    with model_column:
        st.text_input("Ollama chat model", key="llm_model")
        st.caption("Use a model already installed in Ollama, such as llama3.2.")
        st.markdown(f"**Embedding model** · `{defaults.embedding_model}`")
    with temperature_column:
        st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="llm_temperature",
        )
        st.slider(
            "Retrieved chunks (Top K)",
            min_value=1,
            max_value=12,
            step=1,
            key="retrieval_k",
        )

    retrieval_column, rerank_column = st.columns(2)
    with retrieval_column:
        st.selectbox(
            "Retrieval strategy",
            options=("similarity", "mmr"),
            format_func=lambda value: (
                "Similarity + threshold" if value == "similarity" else "MMR diversity"
            ),
            key="retrieval_strategy",
        )
        if st.session_state["retrieval_strategy"] == "similarity":
            st.slider(
                "Minimum relevance",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="score_threshold",
            )
    with rerank_column:
        st.checkbox("Use local LLM reranking", key="reranking_enabled")
        if st.session_state["reranking_enabled"]:
            st.number_input(
                "Reranking candidates",
                min_value=2,
                max_value=30,
                step=1,
                key="rerank_candidates",
            )

    st.markdown("### Vector database")
    database_column, path_column = st.columns(2)
    with database_column:
        st.selectbox(
            "Active database",
            options=("chroma", "faiss"),
            format_func=lambda value: value.upper(),
            key="vector_store_choice",
        )
        st.caption(
            f"{application.manager.count_documents()} indexed chunks in this database."
        )
    with path_column:
        st.text_input(
            "Database location",
            value=str(application.manager.directory),
            disabled=True,
        )
        st.caption("Switching databases selects its existing local index; it does not migrate data.")

    st.markdown("### Appearance & chat")
    appearance_column, memory_column = st.columns(2)
    with appearance_column:
        st.selectbox(
            "Appearance",
            options=("Dark", "Light", "System"),
            key="appearance",
        )
    with memory_column:
        st.checkbox(
            "Use conversation memory for follow-up questions",
            key="memory_enabled",
        )
        st.caption("Conversation history is kept in this browser session.")

    st.caption(
        "Model and retrieval controls apply to this browser session. "
        "Set defaults in `.env` to make them persistent."
    )
    st.divider()
    rebuild_column, history_column = st.columns(2, gap="large")
    with rebuild_column:
        st.markdown("**Rebuild the selected database**")
        confirmed = st.checkbox(
            "Confirm re-indexing every PDF",
            key="confirm_database_rebuild",
        )
        if st.button(
            "Re-index all documents",
            icon=":material/sync:",
            disabled=not confirmed,
            type="primary",
            key="rebuild_database",
        ):
            _rebuild(application)
    with history_column:
        st.markdown("**Conversation history**")
        st.caption("Remove all conversations stored in this browser session.")
        if st.button(
            "Clear all chat history",
            icon=":material/delete_sweep:",
            key="clear_all_history",
        ):
            on_clear_history()
            st.toast("Conversation history cleared.")
            st.rerun()


def _rebuild(application: RAGApplication) -> None:
    with st.status("Rebuilding the selected vector database…", expanded=True) as status:
        progress = st.progress(0, text="Preparing PDFs")
        try:
            added, _ = application.rebuild_index(
                progress_callback=lambda done, total: progress.progress(
                    done / total,
                    text=f"Indexing current PDF · {done}/{total} chunks",
                )
            )
        except (OSError, PDFProcessingError, ValueError, VectorStoreError) as exc:
            status.update(label="Database rebuild failed", state="error")
            st.error(str(exc))
        else:
            status.update(
                label=f"Database rebuilt · {added} chunks indexed",
                state="complete",
            )
            st.toast("The selected database is up to date.")

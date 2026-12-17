"""PDF upload, processing, search, re-index, and deletion controls."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

from src.pdf_loader import PDFProcessingError
from src.vector_store import VectorStoreError

if TYPE_CHECKING:
    from src.application import RAGApplication

STATUS_CLASSES = {
    "Indexed": "status-indexed",
    "Processing": "status-processing",
    "Failed": "status-failed",
    "Uploaded": "status-uploaded",
}


def render_document_manager(application: RAGApplication) -> None:
    """Render the document library and connect actions to local RAG services."""
    st.title("Your documents")
    st.markdown(
        '<p class="page-subtitle">Add academic PDFs to your private, searchable knowledge base.</p>',
        unsafe_allow_html=True,
    )

    upload_key = f"document_upload_{st.session_state['upload_generation']}"
    uploaded_files = st.file_uploader(
        "Drop PDFs here or browse files",
        type=["pdf"],
        accept_multiple_files=True,
        key=upload_key,
        help="PDFs are stored locally in the configured pdfs/ directory.",
    )
    if uploaded_files and st.button(
        f"Upload and index {len(uploaded_files)} file(s)",
        type="primary",
        icon=":material/upload_file:",
        key="upload_and_index",
    ):
        for uploaded in uploaded_files:
            _upload_one(application, uploaded.name, uploaded.getvalue())
        st.session_state["upload_generation"] += 1
        st.rerun()

    records = application.list_documents(
        status_overrides=st.session_state["document_statuses"]
    )
    search_query = st.text_input(
        "Search documents",
        placeholder="Search by filename...",
        icon=":material/search:",
        key="document_search",
    )
    matching = [
        record
        for record in records
        if search_query.casefold() in record.filename.casefold()
        or search_query.casefold() in record.source_path.casefold()
    ]
    st.markdown(
        f'<div class="section-heading">{len(matching)} document'
        f'{"s" if len(matching) != 1 else ""}</div>',
        unsafe_allow_html=True,
    )

    if not matching:
        st.info("No PDFs match this search. Upload a document to get started.")
        return

    for record in matching:
        with st.container(border=True):
            name_column, info_column, status_column, reindex_column, delete_column = (
                st.columns([3.2, 2.2, 1.25, 1.2, 0.9], vertical_alignment="center")
            )
            with name_column:
                st.markdown(
                    f"<strong>📄 {html.escape(record.filename)}</strong>",
                    unsafe_allow_html=True,
                )
                if record.source_path != record.filename:
                    st.caption(record.source_path)
                elif record.status_detail:
                    st.caption(record.status_detail)
            with info_column:
                page_label = (
                    f"{record.page_count} pages"
                    if record.page_count is not None
                    else "Pages unavailable"
                )
                st.caption(
                    f"{page_label}  ·  {record.chunk_count} chunks  ·  "
                    f"{_format_size(record.size_bytes)}"
                )
                st.caption(f"Added {record.uploaded_at}")
            with status_column:
                status_class = STATUS_CLASSES.get(record.status, "status-uploaded")
                st.markdown(
                    f'<span class="status-pill {status_class}">{record.status}</span>',
                    unsafe_allow_html=True,
                )
                if record.status_detail and record.source_path == record.filename:
                    st.caption(record.status_detail)
            with reindex_column:
                if st.button(
                    "Re-index",
                    icon=":material/refresh:",
                    help="Re-extract and rebuild this PDF's vectors.",
                    key=f"reindex_{record.source_path}",
                ):
                    _reindex_one(application, record.source_path)
            with delete_column:
                if st.button(
                    "",
                    icon=":material/delete_outline:",
                    help="Delete the PDF and its indexed chunks.",
                    key=f"delete_pdf_{record.source_path}",
                ):
                    try:
                        application.delete_document(record.source_path)
                    except (OSError, ValueError, VectorStoreError) as exc:
                        st.error(f"Could not delete {record.filename}: {exc}")
                    else:
                        st.session_state["document_statuses"].pop(
                            record.source_path,
                            None,
                        )
                        st.toast(f"Deleted {record.filename}.")
                        st.rerun()


def _upload_one(
    application: RAGApplication,
    filename: str,
    content: bytes,
) -> None:
    with st.status(f"Processing {filename}…", expanded=True) as status:
        progress = st.progress(0, text="Reading PDF pages")
        try:
            source_path, chunks_added, _ = application.upload_and_index(
                filename,
                content,
                progress_callback=lambda done, total: progress.progress(
                    done / total,
                    text=f"Embedding and saving chunks · {done}/{total}",
                ),
            )
        except (
            OSError,
            PDFProcessingError,
            ValueError,
            VectorStoreError,
        ) as exc:
            safe_name = Path(filename.replace("\\", "/")).name
            st.session_state["document_statuses"][safe_name] = "Failed"
            status.update(label=f"Could not index {safe_name}", state="error")
            st.error(str(exc))
        else:
            state = "Indexed" if chunks_added else "Failed"
            st.session_state["document_statuses"][source_path] = state
            if chunks_added:
                status.update(
                    label=f"{filename} indexed · {chunks_added} chunks",
                    state="complete",
                )
                st.toast(f"Added {filename} to your knowledge base.")
            else:
                status.update(
                    label=f"{filename} has no extractable text",
                    state="error",
                )


def _reindex_one(application: RAGApplication, source_path: str) -> None:
    with st.status(f"Re-indexing {Path(source_path).name}…", expanded=True) as status:
        progress = st.progress(0, text="Re-extracting PDF")
        try:
            _, chunks_added, _ = application.index_document(
                source_path,
                force=True,
                progress_callback=lambda done, total: progress.progress(
                    done / total,
                    text=f"Embedding and saving chunks · {done}/{total}",
                ),
            )
        except (OSError, PDFProcessingError, ValueError, VectorStoreError) as exc:
            st.session_state["document_statuses"][source_path] = "Failed"
            status.update(label="Re-indexing failed", state="error")
            st.error(str(exc))
        else:
            state = "Indexed" if chunks_added else "Failed"
            st.session_state["document_statuses"][source_path] = state
            status.update(
                label="Document re-indexed" if chunks_added else "No extractable text",
                state="complete" if chunks_added else "error",
            )
            st.rerun()


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"

"""CollegeAI Streamlit application entrypoint."""

from __future__ import annotations

import logging
import uuid
from dataclasses import replace
from typing import Any

import streamlit as st

from src.application import RAGApplication
from src.config import Settings, configure_logging, load_settings
from src.frontend.components.chat_interface import (
    process_pending_question,
    queue_question,
    render_messages,
    render_welcome,
)
from src.frontend.components.document_manager import render_document_manager
from src.frontend.components.knowledge_dashboard import render_knowledge_dashboard
from src.frontend.components.settings_panel import render_settings
from src.frontend.components.sidebar import render_sidebar
from src.frontend.styles import apply_styles
from src.vector_store import VectorStoreError

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _get_application(settings: Settings) -> RAGApplication:
    """Reuse the local vector-store connection for this Streamlit session."""
    return RAGApplication(settings)


def main() -> None:
    """Configure and render the responsive multi-page Streamlit interface."""
    st.set_page_config(
        page_title="CollegeAI · Academic Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    try:
        defaults = load_settings()
        configure_logging(defaults.log_file)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load application settings: {exc}")
        st.stop()

    _initialize_session(defaults)
    appearance = st.session_state["appearance"]
    apply_styles(appearance)
    active_page = render_sidebar(
        st.session_state["current_page"],
        on_new_chat=_new_conversation,
    )
    st.session_state["current_page"] = active_page
    settings = _effective_settings(defaults)

    try:
        application = _get_application(settings)
    except (OSError, ValueError, VectorStoreError) as exc:
        logger.exception("Could not initialize the selected local vector database.")
        st.error(f"Could not open the selected knowledge base: {exc}")
        st.info("Check the database settings or choose another configured vector store.")
        st.stop()

    if active_page == "Chat":
        _render_chat_page(application)
    elif active_page == "Documents":
        render_document_manager(application)
    elif active_page == "Knowledge Base":
        render_knowledge_dashboard(application)
    else:
        render_settings(
            application,
            defaults,
            on_clear_history=_clear_conversations,
        )


def _initialize_session(settings: Settings) -> None:
    """Create browser-session defaults without overwriting user choices."""
    defaults: dict[str, Any] = {
        "current_page": "Chat",
        "vector_store_choice": settings.vector_store,
        "llm_model": settings.llm_model,
        "llm_temperature": settings.temperature,
        "retrieval_k": settings.retrieval_k,
        "retrieval_strategy": settings.retrieval_strategy,
        "score_threshold": settings.score_threshold,
        "reranking_enabled": settings.reranking_enabled,
        "rerank_candidates": settings.rerank_candidates,
        "appearance": "Dark",
        "memory_enabled": True,
        "conversations": [],
        "document_statuses": {},
        "upload_generation": 0,
        "feedback": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if not st.session_state["conversations"]:
        _new_conversation()
    if not any(
        conversation["id"] == st.session_state.get("active_conversation_id")
        for conversation in st.session_state["conversations"]
    ):
        st.session_state["active_conversation_id"] = st.session_state["conversations"][-1][
            "id"
        ]


def _effective_settings(defaults: Settings) -> Settings:
    """Apply supported session-only model, retrieval, and database preferences."""
    memory_turns = defaults.conversation_turns if st.session_state["memory_enabled"] else 0
    model_name = str(st.session_state["llm_model"]).strip() or defaults.llm_model
    return replace(
        defaults,
        vector_store=st.session_state["vector_store_choice"],
        llm_model=model_name,
        temperature=float(st.session_state["llm_temperature"]),
        retrieval_k=int(st.session_state["retrieval_k"]),
        retrieval_strategy=st.session_state["retrieval_strategy"],
        score_threshold=float(st.session_state["score_threshold"]),
        reranking_enabled=bool(st.session_state["reranking_enabled"]),
        rerank_candidates=int(st.session_state["rerank_candidates"]),
        conversation_turns=memory_turns,
    )


def _render_chat_page(application: RAGApplication) -> None:
    conversation = _active_conversation()
    messages = conversation["messages"]
    if not messages:
        selected_question = render_welcome()
        if selected_question:
            queue_question(conversation, selected_question)
    else:
        st.markdown(
            '<div class="eyebrow">CollegeAI · Research chat</div>',
            unsafe_allow_html=True,
        )
        render_messages(
            messages,
            application.settings.pdf_dir,
            on_regenerate=lambda index: _regenerate_message(conversation, index),
        )

    process_pending_question(application, conversation)
    question = st.chat_input(
        "Ask anything about your college documents...",
        key="chat_composer",
        max_chars=4000,
    )
    if question:
        queue_question(conversation, question)


def _new_conversation() -> None:
    """Create a fresh chat thread and make it active."""
    conversation = {
        "id": uuid.uuid4().hex,
        "title": "New chat",
        "messages": [],
        "history": [],
        "pending": None,
    }
    conversations = st.session_state.get("conversations", [])
    conversations.append(conversation)
    st.session_state["conversations"] = conversations[-20:]
    st.session_state["active_conversation_id"] = conversation["id"]
    st.session_state["current_page"] = "Chat"


def _active_conversation() -> dict[str, Any]:
    conversation_id = st.session_state["active_conversation_id"]
    for conversation in st.session_state["conversations"]:
        if conversation["id"] == conversation_id:
            return conversation
    _new_conversation()
    return st.session_state["conversations"][-1]


def _regenerate_message(conversation: dict[str, Any], message_index: int) -> None:
    """Regenerate an answer and discard later turns that depend on it."""
    messages = conversation["messages"]
    question = next(
        (
            str(message["content"])
            for message in reversed(messages[:message_index])
            if message["role"] == "user"
        ),
        "",
    )
    if not question:
        return
    history_index = sum(
        message["role"] == "assistant"
        for message in messages[:message_index]
    )
    history = conversation["history"][:history_index]
    conversation["history"] = history
    conversation["messages"] = messages[:message_index]
    conversation["pending"] = {
        "question": question,
        "history": list(history),
        "message_id": uuid.uuid4().hex,
    }
    st.rerun()


def _clear_conversations() -> None:
    """Remove all session conversations and replace them with a blank chat."""
    st.session_state["conversations"] = []
    _new_conversation()


if __name__ == "__main__":
    main()

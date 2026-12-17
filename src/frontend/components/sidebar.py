"""Responsive navigation sidebar and session-scoped chat history."""

import re
from collections.abc import Callable

import streamlit as st

PAGES = (
    ("Chat", ":material/forum:"),
    ("Documents", ":material/picture_as_pdf:"),
    ("Knowledge Base", ":material/storage:"),
    ("Settings", ":material/tune:"),
)


def render_sidebar(active_page: str, on_new_chat: Callable[[], None]) -> str:
    """Render the product navigation, chat list, and local-only profile."""
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">✦</div>'
            '<div><div class="brand-name">CollegeAI</div>'
            '<div class="brand-caption">Academic assistant</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button(
            "New chat",
            icon=":material/add:",
            type="primary",
            use_container_width=True,
            key="sidebar_new_chat",
        ):
            on_new_chat()

        st.markdown('<div class="section-heading">Workspace</div>', unsafe_allow_html=True)
        for page, icon in PAGES:
            if st.button(
                page,
                icon=icon,
                type="primary" if active_page == page else "secondary",
                use_container_width=True,
                key=f"navigate_{page}",
            ):
                st.session_state["current_page"] = page
                st.rerun()

        st.markdown('<div class="section-heading">Recent chats</div>', unsafe_allow_html=True)
        conversations = st.session_state.get("conversations", [])
        if not conversations:
            st.caption("Your conversations will appear here.")
        for conversation in reversed(conversations[-8:]):
            conversation_id = conversation["id"]
            title = conversation.get("title") or "New chat"
            title = title if len(title) <= 23 else f"{title[:20]}…"
            title = re.sub(r"[`*_{}\[\]()#+.!>\\-]", " ", title)
            title_column, delete_column = st.columns([0.82, 0.18], gap="small")
            with title_column:
                if st.button(
                    title,
                    type="primary"
                    if conversation_id
                    == st.session_state.get("active_conversation_id")
                    else "secondary",
                    use_container_width=True,
                    key=f"open_conversation_{conversation_id}",
                ):
                    st.session_state["active_conversation_id"] = conversation_id
                    st.session_state["current_page"] = "Chat"
                    st.rerun()
            with delete_column:
                if st.button(
                    "",
                    icon=":material/delete_outline:",
                    type="tertiary",
                    help="Delete this conversation",
                    key=f"delete_conversation_{conversation_id}",
                ):
                    st.session_state["conversations"] = [
                        item
                        for item in conversations
                        if item["id"] != conversation_id
                    ]
                    if (
                        conversation_id
                        == st.session_state.get("active_conversation_id")
                    ):
                        on_new_chat()
                    st.rerun()

        with st.expander("Help & about", expanded=False):
            st.markdown(
                "CollegeAI answers from your indexed college PDFs. "
                "Keep Ollama running locally for private, on-device responses."
            )
            st.caption("CollegeAI · Local academic knowledge")

        st.markdown(
            '<div class="profile-card"><span class="profile-avatar">C</span>'
            '<span><strong>Campus workspace</strong><br>'
            '<small>Local Ollama · Private</small></span></div>',
            unsafe_allow_html=True,
        )
    return st.session_state.get("current_page", active_page)

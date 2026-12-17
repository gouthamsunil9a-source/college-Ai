"""Welcome state, streamed conversation layout, and message actions."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st
import streamlit.components.v1 as components

from src.chatbot import ChatbotError
from src.frontend.components.source_cards import render_source_cards
from src.pdf_loader import PDFProcessingError
from src.vector_store import VectorStoreError

SUGGESTED_QUESTIONS = (
    "What are the examination regulations?",
    "Explain the attendance requirements.",
    "What is the admission procedure?",
    "Summarize the uploaded syllabus.",
)

if TYPE_CHECKING:
    from src.application import RAGApplication


def render_welcome() -> str | None:
    """Render the empty-chat hero and return a selected suggested question."""
    st.markdown(
        '<div class="hero">'
        '<div class="hero-pill"><span class="hero-dot"></span> Your local campus library</div>'
        "<h1>Your College<br>Knowledge Assistant</h1>"
        '<p class="hero-copy">Hello! I can help you explore academic regulations, '
        "examination guidelines, syllabi, admission procedures, and other "
        "uploaded resources.</p>"
        '<p class="hero-copy" style="margin-top:0.65rem">'
        "Your academic knowledge, one conversation away.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-heading">Try asking</div>', unsafe_allow_html=True)
    selected_question: str | None = None
    for row_start in range(0, len(SUGGESTED_QUESTIONS), 2):
        first_column, second_column = st.columns(2, gap="medium")
        for column, question in zip(
            (first_column, second_column),
            SUGGESTED_QUESTIONS[row_start : row_start + 2],
        ):
            with column:
                if st.button(
                    question,
                    icon=":material/arrow_outward:",
                    use_container_width=True,
                    key=f"suggestion_{row_start}_{question}",
                ):
                    selected_question = question
    return selected_question


def render_messages(
    messages: list[dict[str, Any]],
    pdf_directory: Path,
    on_regenerate: Callable[[int], None],
) -> None:
    """Render user and assistant messages with markdown, citations, and actions."""
    for message_index, message in enumerate(messages):
        role = str(message["role"])
        message_id = str(message["id"])
        with st.chat_message(role):
            st.markdown(str(message["content"]))
            if role != "assistant":
                continue
            render_source_cards(
                message.get("sources", []),
                pdf_directory,
                key_prefix=message_id,
            )
            if message.get("error"):
                continue

            copy_column, regenerate_column, up_column, down_column, _ = st.columns(
                [0.13, 0.19, 0.1, 0.1, 0.48],
                gap="small",
            )
            with copy_column:
                _render_copy_button(str(message["content"]))
            with regenerate_column:
                if st.button(
                    "Regenerate",
                    icon=":material/refresh:",
                    help="Generate another grounded answer.",
                    key=f"regenerate_{message_id}",
                ):
                    on_regenerate(message_index)
            with up_column:
                if st.button(
                    "",
                    icon=":material/thumb_up:",
                    help="This answer was helpful",
                    key=f"thumbs_up_{message_id}",
                ):
                    st.session_state["feedback"][message_id] = "up"
                    st.toast("Thanks for the feedback.")
            with down_column:
                if st.button(
                    "",
                    icon=":material/thumb_down:",
                    help="This answer needs improvement",
                    key=f"thumbs_down_{message_id}",
                ):
                    st.session_state["feedback"][message_id] = "down"
                    st.toast("Feedback saved for this session.")


def process_pending_question(
    application: RAGApplication,
    conversation: dict[str, Any],
) -> None:
    """Run a queued question after showing its user message in the transcript."""
    pending = conversation.get("pending")
    if not pending:
        return
    question = str(pending["question"])
    history = list(pending["history"])
    with st.chat_message("assistant"):
        with st.spinner("Searching your college knowledge base…"):
            try:
                answer = application.answer(question, history)
                answer_message = {
                    "id": pending["message_id"],
                    "role": "assistant",
                    "content": answer.text,
                    "sources": [
                        {
                            "tag": citation.tag,
                            "source": citation.source,
                            "source_path": citation.source_path,
                            "page": citation.page,
                            "snippet": citation.snippet,
                        }
                        for citation in answer.citations
                    ],
                }
                conversation["history"].append((question, answer.text))
            except (ChatbotError, PDFProcessingError, VectorStoreError, ValueError) as exc:
                answer_message = {
                    "id": pending["message_id"],
                    "role": "assistant",
                    "content": f"**I couldn't complete that request.** {exc}",
                    "sources": [],
                    "error": True,
                }
            conversation["messages"].append(answer_message)
            conversation["pending"] = None
    st.rerun()


def queue_question(conversation: dict[str, Any], question: str) -> None:
    """Add the user turn and defer answer generation to the next rerun."""
    clean_question = question.strip()
    if not clean_question:
        return
    conversation["messages"].append(
        {"id": _new_message_id(), "role": "user", "content": clean_question}
    )
    conversation["pending"] = {
        "question": clean_question,
        "history": list(conversation["history"]),
        "message_id": _new_message_id(),
    }
    if conversation.get("title") == "New chat":
        conversation["title"] = clean_question[:42]
    st.rerun()


def _render_copy_button(answer: str) -> None:
    payload = (
        json.dumps(answer, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    component_html = f"""
    <button id="copy-answer" type="button" aria-label="Copy answer">
      <span>Copy</span>
    </button>
    <style>
      body {{ margin: 0; background: transparent; }}
      button {{
        border: 1px solid rgba(145,160,183,.22);
        border-radius: 8px;
        background: transparent;
        color: #aab6c9;
        padding: 6px 10px;
        font: 600 12px Inter, system-ui, sans-serif;
        cursor: pointer;
      }}
      button:hover {{ border-color: #9c8cff; color: #d7d0ff; }}
    </style>
    <script>
      const answerText = {payload};
      document.getElementById("copy-answer").addEventListener("click", async () => {{
        const button = document.getElementById("copy-answer");
        try {{
          await navigator.clipboard.writeText(answerText);
        }} catch (error) {{
          const field = document.createElement("textarea");
          field.value = answerText;
          document.body.appendChild(field);
          field.select();
          document.execCommand("copy");
          field.remove();
        }}
        button.querySelector("span").textContent = "Copied";
        setTimeout(() => button.querySelector("span").textContent = "Copy", 1200);
      }});
    </script>
    """
    components.html(component_html, height=36, scrolling=False)


def _new_message_id() -> str:
    return uuid.uuid4().hex

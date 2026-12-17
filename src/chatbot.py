"""RAG question answering and short-lived conversational context."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from src.config import Settings
from src.prompts import ANSWER_PROMPT
from src.retriever import Citation, Retriever

logger = logging.getLogger(__name__)
NO_ANSWER = "I couldn't find that information in the uploaded documents."
CITATION_PATTERN = re.compile(r" ?\[(S\d+)\]")


@dataclass(frozen=True)
class Answer:
    """Generated response and only the source pages referenced in that response."""

    text: str
    citations: tuple[Citation, ...]


class ChatbotError(RuntimeError):
    """Raised when the local language model cannot answer a request."""


class RAGChatbot:
    """Coordinate retrieval, grounded generation, and in-memory chat history."""

    def __init__(
        self,
        retriever: Retriever,
        model: Runnable,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.chain = ANSWER_PROMPT | model | StrOutputParser()
        self.settings = settings
        self.history: list[tuple[str, str]] = []

    def ask(self, question: str) -> Answer:
        """Answer a question using retrieved passages and retain a bounded history."""
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        retrieved = self.retriever.retrieve(question, self.history)
        if not retrieved.text:
            answer_text = NO_ANSWER
            self._remember(question, answer_text)
            return Answer(text=answer_text, citations=())

        history_text = "\n".join(
            f"User: {previous_question}\nAssistant: {previous_answer}"
            for previous_question, previous_answer in self.history
        ) or "(No previous conversation.)"
        try:
            raw_answer = self.chain.invoke(
                {
                    "history": history_text,
                    "context": retrieved.text,
                    "question": question,
                }
            ).strip()
        except Exception as exc:
            logger.exception("Local Ollama answer generation failed.")
            raise ChatbotError(
                "Could not generate an answer. Confirm Ollama is running and "
                "the configured "
                f"chat model is installed. Details: {exc}"
            ) from exc

        cited_tags = set(CITATION_PATTERN.findall(raw_answer))
        valid_citations = tuple(
            citation
            for tag, citation in retrieved.citations.items()
            if tag in cited_tags
        )
        valid_tags = {citation.tag for citation in valid_citations}

        def retain_valid_citation(match: re.Match[str]) -> str:
            if match.group(1) not in valid_tags:
                return ""
            prefix = " " if match.group(0).startswith(" ") else ""
            return f"{prefix}[{match.group(1)}]"

        answer_text = CITATION_PATTERN.sub(
            retain_valid_citation,
            raw_answer,
        ).strip()
        if not answer_text or not valid_citations:
            answer_text = NO_ANSWER
            valid_citations = ()
        self._remember(question, answer_text)
        return Answer(text=answer_text, citations=valid_citations)

    def clear_history(self) -> None:
        """Forget all in-memory conversation turns."""
        self.history.clear()

    def _remember(self, question: str, answer: str) -> None:
        if self.settings.conversation_turns == 0:
            return
        self.history.append((question, answer))
        self.history = self.history[-self.settings.conversation_turns :]

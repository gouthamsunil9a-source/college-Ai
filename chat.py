"""Interactive terminal interface for the local PDF RAG application."""

from __future__ import annotations

import logging

from src.chatbot import ChatbotError, RAGChatbot
from src.config import configure_logging, load_settings
from src.embeddings import create_embeddings
from src.llm import create_chat_model
from src.retriever import Retriever
from src.reranker import LocalLLMReranker
from src.vector_store import VectorStoreError, VectorStoreManager

logger = logging.getLogger(__name__)


def main() -> int:
    """Start an interactive terminal chat session."""
    try:
        settings = load_settings()
        configure_logging(settings.log_file)
        manager = VectorStoreManager(settings, create_embeddings(settings))
        store = manager.load()
        reranker = (
            LocalLLMReranker(
                create_chat_model(settings),
                candidates=settings.rerank_candidates,
            )
            if settings.reranking_enabled
            else None
        )
        chatbot = RAGChatbot(
            retriever=Retriever(store, settings, reranker),
            model=create_chat_model(settings),
            settings=settings,
        )
    except (VectorStoreError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    print("College PDF assistant ready. Type /help for commands or /quit to exit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if question.lower() in {"/quit", "exit", "quit", "bye"}:
            print("Goodbye!")
            return 0
        if question.lower() == "/help":
            print("Commands: /clear clears conversation history; /quit exits.")
            continue
        if question.lower() == "/clear":
            chatbot.clear_history()
            print("Conversation history cleared.")
            continue
        if not question:
            continue

        try:
            answer = chatbot.ask(question)
        except (ChatbotError, VectorStoreError, ValueError) as exc:
            print(f"Error: {exc}")
            continue
        print(f"\nAssistant: {answer.text}")
        if answer.citations:
            print("Sources:")
            for citation in answer.citations:
                page = f"page {citation.page}" if citation.page > 0 else "page unknown"
                print(f"  [{citation.tag}] {citation.source}, {page}")


if __name__ == "__main__":
    raise SystemExit(main())

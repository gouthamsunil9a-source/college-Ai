"""Factory for the configured local Ollama chat model."""

from langchain_ollama import ChatOllama

from src.config import Settings


def create_chat_model(settings: Settings) -> ChatOllama:
    """Create the local chat model with the configured model and temperature."""
    return ChatOllama(
        model=settings.llm_model,
        temperature=settings.temperature,
        base_url=settings.ollama_base_url,
    )

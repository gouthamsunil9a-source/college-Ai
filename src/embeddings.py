"""Factory for the configured local Ollama embedding model."""

from langchain_ollama import OllamaEmbeddings

from src.config import Settings


def create_embeddings(settings: Settings) -> OllamaEmbeddings:
    """Create embeddings using the model and Ollama endpoint from settings."""
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )

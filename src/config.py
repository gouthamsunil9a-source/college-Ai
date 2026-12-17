"""Environment-backed application settings."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Validated settings shared by ingestion, retrieval, and chat."""

    pdf_dir: Path
    vector_store: str
    chroma_dir: Path
    faiss_dir: Path
    embedding_model: str
    llm_model: str
    ollama_base_url: str
    temperature: float
    chunk_size: int
    chunk_overlap: int
    batch_size: int
    retrieval_k: int
    retrieval_strategy: str
    score_threshold: float
    mmr_fetch_k: int
    reranking_enabled: bool
    rerank_candidates: int
    conversation_turns: int
    log_file: Path

    def __post_init__(self) -> None:
        if self.vector_store not in {"chroma", "faiss"}:
            raise ValueError("RAG_VECTOR_STORE must be 'chroma' or 'faiss'.")
        if self.retrieval_strategy not in {"similarity", "mmr"}:
            raise ValueError("RAG_RETRIEVAL_STRATEGY must be 'similarity' or 'mmr'.")
        if self.chunk_size <= 0:
            raise ValueError("RAG_CHUNK_SIZE must be greater than zero.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "RAG_CHUNK_OVERLAP must be >= 0 and smaller than chunk size."
            )
        if (
            self.batch_size <= 0
            or self.retrieval_k <= 0
            or self.mmr_fetch_k <= 0
            or self.rerank_candidates <= 0
        ):
            raise ValueError(
                "Batch size and retrieval counts must be greater than zero."
            )
        if self.conversation_turns < 0:
            raise ValueError("RAG_CONVERSATION_TURNS cannot be negative.")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("RAG_SCORE_THRESHOLD must be between 0 and 1.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("RAG_TEMPERATURE must be between 0 and 2.")
        if not self.embedding_model.strip() or not self.llm_model.strip():
            raise ValueError("Embedding and LLM model names cannot be empty.")


def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings() -> Settings:
    """Load ``.env`` and validate settings, resolving relative paths at project root."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        pdf_dir=_path_from_env("RAG_PDF_DIR", "pdfs"),
        vector_store=os.getenv("RAG_VECTOR_STORE", "chroma").strip().lower(),
        chroma_dir=_path_from_env("RAG_CHROMA_DIR", "chroma_db"),
        faiss_dir=_path_from_env("RAG_FAISS_DIR", "faiss_db"),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text").strip(),
        llm_model=os.getenv("RAG_LLM_MODEL", "llama3.2").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        temperature=float(os.getenv("RAG_TEMPERATURE", "0")),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "700")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "100")),
        batch_size=int(os.getenv("RAG_BATCH_SIZE", "32")),
        retrieval_k=int(os.getenv("RAG_RETRIEVAL_K", "5")),
        retrieval_strategy=os.getenv(
            "RAG_RETRIEVAL_STRATEGY", "similarity"
        ).strip().lower(),
        score_threshold=float(os.getenv("RAG_SCORE_THRESHOLD", "0.2")),
        mmr_fetch_k=int(os.getenv("RAG_MMR_FETCH_K", "20")),
        reranking_enabled=os.getenv("RAG_RERANKING_ENABLED", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        rerank_candidates=int(os.getenv("RAG_RERANK_CANDIDATES", "10")),
        conversation_turns=int(os.getenv("RAG_CONVERSATION_TURNS", "4")),
        log_file=_path_from_env("RAG_LOG_FILE", "logs/college_rag.log"),
    )


def configure_logging(log_file: Path) -> None:
    """Configure console and rotating-by-process append-only file logging."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )

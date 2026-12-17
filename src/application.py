"""Application services shared by the terminal and Streamlit interfaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pypdf import PdfReader

from src.chatbot import Answer, RAGChatbot
from src.config import Settings
from src.embeddings import create_embeddings
from src.llm import create_chat_model
from src.pdf_loader import LoadedPDFs, iter_pdf_documents
from src.reranker import LocalLLMReranker
from src.retriever import Retriever
from src.text_splitter import split_documents
from src.vector_store import Store, VectorStoreManager

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class DocumentRecord:
    """Display-ready information about one uploaded PDF."""

    source_path: str
    filename: str
    size_bytes: int
    uploaded_at: str
    page_count: int | None
    chunk_count: int
    status: str
    status_detail: str = ""


@dataclass(frozen=True)
class KnowledgeStats:
    """Summary metrics for the selected local vector database."""

    document_count: int
    page_count: int
    chunk_count: int
    last_indexed_at: str | None
    database_path: Path


class RAGApplication:
    """Use the existing RAG modules to answer, index, list, and delete PDFs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.manager = VectorStoreManager(settings, create_embeddings(settings))
        self.manager.load()

    @property
    def store(self) -> Store | None:
        """Return the active store, including one created during first indexing."""
        return self.manager.store

    def answer(
        self,
        question: str,
        history: list[tuple[str, str]],
    ) -> Answer:
        """Return a grounded answer with only cited retrieved pages."""
        reranker = (
            LocalLLMReranker(
                create_chat_model(self.settings),
                candidates=self.settings.rerank_candidates,
            )
            if self.settings.reranking_enabled
            else None
        )
        chatbot = RAGChatbot(
            retriever=Retriever(self.store, self.settings, reranker),
            model=create_chat_model(self.settings),
            settings=self.settings,
        )
        chatbot.history = (
            history[-self.settings.conversation_turns :]
            if self.settings.conversation_turns
            else []
        )
        return chatbot.ask(question)

    def upload_and_index(
        self,
        filename: str,
        content: bytes,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[str, int, int]:
        """Save a PDF safely and index only that source file."""
        safe_name = Path(filename.replace("\\", "/")).name
        if not safe_name or Path(safe_name).suffix.lower() != ".pdf":
            raise ValueError("Choose a file with a .pdf extension.")
        if not content:
            raise ValueError("The uploaded PDF is empty.")

        self.settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        destination = self._resolve_pdf_path(safe_name)
        temporary_path = destination.with_name(
            f".{destination.name}.{uuid4().hex}.tmp"
        )
        try:
            temporary_path.write_bytes(content)
            temporary_path.replace(destination)
        except OSError as exc:
            raise OSError(f"Could not save uploaded PDF {safe_name}: {exc}") from exc
        finally:
            temporary_path.unlink(missing_ok=True)

        return self.index_document(safe_name, progress_callback=progress_callback)

    def index_document(
        self,
        source_path: str,
        force: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[str, int, int]:
        """Extract, chunk, and index one PDF, optionally replacing its vectors."""
        safe_source = self._relative_source_path(source_path)
        corpora = iter_pdf_documents(
            self.settings.pdf_dir,
            source_paths={safe_source},
        )
        corpus = next(corpora, None)
        if corpus is None:
            raise FileNotFoundError(f"PDF not found: {safe_source}")
        return self._index_corpus(corpus, force, progress_callback)

    def rebuild_index(
        self,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[int, int]:
        """Re-index all PDFs and remove index entries for files no longer present."""
        self.settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        current_sources = {
            path.relative_to(self.settings.pdf_dir).as_posix()
            for path in self.settings.pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        }
        for indexed_source in list(self.manager.manifest["sources"]):
            if indexed_source not in current_sources:
                self.manager.delete_document(indexed_source)

        added_chunks = 0
        skipped_sources = 0
        for corpus in iter_pdf_documents(self.settings.pdf_dir):
            added, skipped = self._index_corpus(
                corpus,
                force=True,
                progress_callback=progress_callback,
            )
            added_chunks += added
            skipped_sources += skipped
        return added_chunks, skipped_sources

    def delete_document(self, source_path: str) -> bool:
        """Delete a PDF's vectors and then remove its local file."""
        safe_source = self._relative_source_path(source_path)
        deleted_from_index = self.manager.delete_document(safe_source)
        pdf_path = self._resolve_pdf_path(safe_source)
        was_present = pdf_path.exists()
        if was_present:
            try:
                pdf_path.unlink()
            except OSError as exc:
                raise OSError(
                    f"Removed indexed chunks but could not delete {safe_source}: {exc}"
                ) from exc
        return deleted_from_index or was_present

    def list_documents(
        self,
        status_overrides: dict[str, str] | None = None,
    ) -> list[DocumentRecord]:
        """List local PDFs with index status, size, pages, and chunk counts."""
        self.settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        records: list[DocumentRecord] = []
        pdf_paths = sorted(
            (
                path
                for path in self.settings.pdf_dir.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: path.as_posix().casefold(),
        )
        for pdf_path in pdf_paths:
            source_path = pdf_path.relative_to(self.settings.pdf_dir).as_posix()
            indexed = self.manager.manifest["sources"].get(source_path, {})
            override_status = (status_overrides or {}).get(source_path)
            status_detail = ""
            page_count = indexed.get("page_count")
            if page_count is None:
                page_count, status_detail = self._read_page_count(pdf_path)
            chunk_count = len(indexed.get("ids", []))
            if override_status:
                status = override_status
            elif indexed.get("complete") is True and chunk_count:
                status = "Indexed"
            elif indexed.get("complete") is True:
                status = "Failed"
                status_detail = "No extractable text was found."
            elif indexed:
                status = "Processing"
            else:
                status = "Uploaded"

            try:
                stat = pdf_path.stat()
            except OSError:
                continue
            records.append(
                DocumentRecord(
                    source_path=source_path,
                    filename=pdf_path.name,
                    size_bytes=stat.st_size,
                    uploaded_at=self._format_time(stat.st_mtime),
                    page_count=page_count,
                    chunk_count=chunk_count,
                    status=status,
                    status_detail=status_detail,
                )
            )
        return records

    def knowledge_stats(self) -> KnowledgeStats:
        """Summarize indexed PDFs and vector database status."""
        indexed = [
            record
            for record in self.manager.manifest["sources"].values()
            if record.get("complete") is True
        ]
        page_count = sum(int(record.get("page_count", 0)) for record in indexed)
        chunk_count = self.manager.count_documents()
        timestamps = [
            str(record["updated_at"])
            for record in indexed
            if record.get("updated_at")
        ]
        last_indexed = max(timestamps) if timestamps else None
        return KnowledgeStats(
            document_count=len(indexed),
            page_count=page_count,
            chunk_count=chunk_count,
            last_indexed_at=last_indexed,
            database_path=self.manager.directory,
        )

    def _index_corpus(
        self,
        corpus: LoadedPDFs,
        force: bool,
        progress_callback: ProgressCallback | None,
    ) -> tuple[str, int, int]:
        source_path, fingerprint = next(iter(corpus.source_fingerprints.items()))
        chunks = split_documents(
            corpus.documents,
            self.settings.chunk_size,
            self.settings.chunk_overlap,
        )
        metadata: dict[str, dict[str, Any]] = {
            source_path: {
                "page_count": corpus.page_count,
                "file_size_bytes": corpus.file_size_bytes,
            }
        }
        added, skipped = self.manager.index_documents(
            chunks,
            source_fingerprints={source_path: fingerprint},
            source_metadata=metadata,
            force=force,
            progress_callback=progress_callback,
        )
        return source_path, added, skipped

    def _relative_source_path(self, source_path: str) -> str:
        root = self.settings.pdf_dir.resolve()
        resolved = (root / source_path).resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                "PDF path must remain inside the configured PDF directory."
            ) from exc
        if relative.suffix.lower() != ".pdf":
            raise ValueError("Only PDF documents can be indexed.")
        return relative.as_posix()

    def _resolve_pdf_path(self, source_path: str) -> Path:
        return self.settings.pdf_dir.resolve() / self._relative_source_path(source_path)

    @staticmethod
    def _read_page_count(pdf_path: Path) -> tuple[int | None, str]:
        try:
            reader = PdfReader(str(pdf_path), strict=False)
            if reader.is_encrypted and not reader.decrypt(""):
                return None, "Password-protected PDF."
            return len(reader.pages), ""
        except Exception as exc:
            return None, str(exc)

    @staticmethod
    def _format_time(timestamp: float) -> str:
        return datetime.fromtimestamp(timestamp, timezone.utc).astimezone().strftime(
            "%b %d, %Y"
        )

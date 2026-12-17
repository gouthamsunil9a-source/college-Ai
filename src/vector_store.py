"""Persistent Chroma and FAISS vector-store management."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import Settings

logger = logging.getLogger(__name__)

Store = Chroma | FAISS
MANIFEST_VERSION = 1
CHROMA_COLLECTION = "college_rag"


class VectorStoreError(RuntimeError):
    """Raised for invalid, incompatible, or unavailable vector stores."""


def make_chunk_ids(documents: list[Document]) -> list[str]:
    """Generate deterministic IDs so unchanged chunks can be safely re-indexed."""
    ids: list[str] = []
    for chunk_number, document in enumerate(documents):
        source_path = str(
            document.metadata.get("source_path", document.metadata.get("source", ""))
        )
        fingerprint = str(document.metadata.get("fingerprint", ""))
        page = str(document.metadata.get("page", ""))
        start_index = str(document.metadata.get("start_index", chunk_number))
        identity = "\0".join(
            (source_path, fingerprint, page, start_index, document.page_content)
        )
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())
    return ids


class VectorStoreManager:
    """Open and maintain one persistent vector store and its index manifest."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.backend = settings.vector_store
        self.directory = (
            settings.chroma_dir if self.backend == "chroma" else settings.faiss_dir
        )
        self.manifest_path = self.directory / "college_rag_manifest.json"
        self.store: Store | None = None
        self.manifest: dict[str, Any] = {
            "version": MANIFEST_VERSION,
            "backend": self.backend,
            "embedding_model": settings.embedding_model,
            "sources": {},
        }

    def load(self) -> Store | None:
        """Load a persisted index, or initialize an empty Chroma collection."""
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            if self.backend == "chroma":
                self.store = Chroma(
                    collection_name=CHROMA_COLLECTION,
                    collection_metadata={"hnsw:space": "cosine"},
                    persist_directory=str(self.directory),
                    embedding_function=self.embeddings,
                )
            else:
                index_path = self.directory / "index.faiss"
                docstore_path = self.directory / "index.pkl"
                if index_path.exists() != docstore_path.exists():
                    raise VectorStoreError(
                        f"Incomplete FAISS index in {self.directory}; rebuild it."
                    )
                if index_path.exists():
                    logger.warning(
                        "FAISS loads a local pickle file. Only load an index "
                        "you created "
                        "and trust; a modified index.pkl can execute code."
                    )
                    self.store = FAISS.load_local(
                        str(self.directory),
                        self.embeddings,
                        normalize_L2=True,
                        allow_dangerous_deserialization=True,
                    )

            if self.manifest_path.exists():
                self.manifest = self._read_manifest()
                self._validate_manifest()
                expected_chunks = sum(
                    len(record.get("ids", []))
                    for record in self.manifest["sources"].values()
                    if record.get("complete") is True
                )
                if expected_chunks and self._store_count() == 0:
                    raise VectorStoreError(
                        "The index manifest references chunks, but the vector store "
                        "is empty. "
                        "The index may be damaged; rebuild it in a new store directory."
                    )
            elif self.store is not None and self._store_count() > 0:
                raise VectorStoreError(
                    "This index has data but no college_rag_manifest.json. "
                    "To avoid duplicate chunks and unknown embedding models, choose "
                    "a new "
                    "store directory or rebuild the index."
                )
            return self.store
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Could not open the {self.backend} vector store at "
                f"{self.directory}: {exc}"
            ) from exc

    def index_documents(
        self,
        chunks: list[Document],
        source_fingerprints: dict[str, str] | None = None,
        source_metadata: dict[str, dict[str, Any]] | None = None,
        force: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Add changed source documents and update their manifest records."""
        if self.store is None and self.backend == "chroma":
            self.load()
        if not chunks and not source_fingerprints:
            raise VectorStoreError("There are no text chunks to index.")

        grouped: dict[str, list[Document]] = {}
        for chunk in chunks:
            source_path = str(chunk.metadata.get("source_path", ""))
            fingerprint = str(chunk.metadata.get("fingerprint", ""))
            if not source_path or not fingerprint:
                raise VectorStoreError(
                    "Every chunk must include source_path and fingerprint metadata."
                )
            grouped.setdefault(source_path, []).append(chunk)

        fingerprints_by_source = dict(source_fingerprints or {})
        for source_path, source_chunks in grouped.items():
            fingerprint = str(source_chunks[0].metadata["fingerprint"])
            if (
                source_path in fingerprints_by_source
                and fingerprints_by_source[source_path] != fingerprint
            ):
                raise VectorStoreError(f"Fingerprint mismatch for {source_path}.")
            fingerprints_by_source[source_path] = fingerprint

        added_chunks = 0
        skipped_sources = 0
        for source_path, fingerprint in fingerprints_by_source.items():
            source_chunks = grouped.get(source_path, [])
            if any(
                str(chunk.metadata["fingerprint"]) != fingerprint
                for chunk in source_chunks
            ):
                raise VectorStoreError(
                    f"Chunks for {source_path} have inconsistent fingerprints."
                )
            existing = self.manifest["sources"].get(source_path)
            if (
                existing
                and existing.get("fingerprint") == fingerprint
                and existing.get("complete") is True
                and not force
            ):
                skipped_sources += 1
                logger.info("Unchanged PDF; skipping: %s", source_path)
                continue

            if not source_chunks:
                if existing and existing.get("ids") and self.store is not None:
                    self._delete_ids(existing["ids"])
                    self._persist()
                self.manifest["sources"][source_path] = {
                    "fingerprint": fingerprint,
                    "ids": [],
                    "chunk_count": 0,
                    "complete": True,
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    **(source_metadata or {}).get(source_path, {}),
                }
                self._write_manifest()
                logger.warning(
                    "Removed stale indexed text because the updated PDF has "
                    "no extractable text: %s",
                    source_path,
                )
                continue

            ids = make_chunk_ids(source_chunks)
            if existing and existing.get("ids") and self.store is not None:
                self._delete_ids(existing["ids"])
                self._persist()

            self.manifest["sources"][source_path] = {
                "fingerprint": fingerprint,
                "ids": ids,
                "chunk_count": len(ids),
                "complete": False,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **(source_metadata or {}).get(source_path, {}),
            }
            self._write_manifest()

            for start in range(0, len(source_chunks), self.settings.batch_size):
                batch = source_chunks[start : start + self.settings.batch_size]
                batch_ids = ids[start : start + self.settings.batch_size]
                try:
                    if self.store is None:
                        self.store = FAISS.from_documents(
                            batch,
                            self.embeddings,
                            ids=batch_ids,
                            normalize_L2=True,
                        )
                    else:
                        self.store.add_documents(batch, ids=batch_ids)
                    self._persist()
                except Exception as exc:
                    raise VectorStoreError(
                        f"Could not embed or store chunks from {source_path}. "
                        "Check that Ollama is running and the embedding model "
                        "is available. "
                        f"Details: {exc}"
                    ) from exc
                added_chunks += len(batch)
                logger.info(
                    "Indexed %s: %s/%s chunks.",
                    source_path,
                    min(start + len(batch), len(source_chunks)),
                    len(source_chunks),
                )
                if progress_callback:
                    progress_callback(
                        min(start + len(batch), len(source_chunks)),
                        len(source_chunks),
                    )

            self.manifest["sources"][source_path]["complete"] = True
            self._write_manifest()

        return added_chunks, skipped_sources

    def is_source_unchanged(self, source_path: str, fingerprint: str) -> bool:
        """Check the manifest before opening and extracting an unchanged PDF."""
        record = self.manifest["sources"].get(source_path)
        return bool(
            record
            and record.get("fingerprint") == fingerprint
            and record.get("complete") is True
        )

    def delete_document(self, source: str) -> bool:
        """Remove one indexed PDF by relative path or unique filename."""
        if self.store is None:
            self.load()
        candidates = [
            path
            for path in self.manifest["sources"]
            if path == source or Path(path).name == source
        ]
        if len(candidates) > 1:
            raise VectorStoreError(
                f"'{source}' matches multiple PDFs; use a relative path: "
                f"{', '.join(candidates)}"
            )
        if not candidates:
            return False

        source_path = candidates[0]
        record = self.manifest["sources"][source_path]
        self._delete_ids(record.get("ids", []))
        self._persist()
        del self.manifest["sources"][source_path]
        self._write_manifest()
        return True

    def _delete_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        if self.store is None:
            raise VectorStoreError(
                "Cannot delete document chunks because the index is missing."
            )
        for start in range(0, len(ids), self.settings.batch_size):
            self.store.delete(ids=ids[start : start + self.settings.batch_size])

    def _store_count(self) -> int:
        if isinstance(self.store, Chroma):
            return self.store._collection.count()
        if isinstance(self.store, FAISS):
            return int(self.store.index.ntotal)
        return 0

    def count_documents(self) -> int:
        """Return the number of chunks currently stored."""
        return self._store_count()

    def _persist(self) -> None:
        if isinstance(self.store, FAISS):
            self.store.save_local(str(self.directory))

    def _read_manifest(self) -> dict[str, Any]:
        try:
            with self.manifest_path.open(encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(
                f"Could not read index manifest {self.manifest_path}: {exc}"
            ) from exc
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("sources"), dict
        ):
            raise VectorStoreError(f"Invalid index manifest: {self.manifest_path}")
        return manifest

    def _validate_manifest(self) -> None:
        if self.manifest.get("version") != MANIFEST_VERSION:
            raise VectorStoreError(
                "Unsupported vector-store manifest version; rebuild the index."
            )
        if self.manifest.get("backend") != self.backend:
            raise VectorStoreError(
                f"Index was built with {self.manifest.get('backend')}, "
                f"not {self.backend}."
            )
        if self.manifest.get("embedding_model") != self.settings.embedding_model:
            raise VectorStoreError(
                "The configured embedding model does not match the model used "
                "to build this "
                f"index ({self.manifest.get('embedding_model')}). Use the "
                "original model or "
                "build a separate index."
            )
        has_indexed_chunks = any(
            record.get("ids") for record in self.manifest["sources"].values()
        )
        if self.store is None and has_indexed_chunks:
            raise VectorStoreError(
                f"Manifest exists but the {self.backend} index is missing from "
                f"{self.directory}."
            )

    def _write_manifest(self) -> None:
        temporary_path = self.manifest_path.with_suffix(".tmp")
        try:
            with temporary_path.open("w", encoding="utf-8") as manifest_file:
                json.dump(self.manifest, manifest_file, ensure_ascii=False, indent=2)
                manifest_file.flush()
                os.fsync(manifest_file.fileno())
            temporary_path.replace(self.manifest_path)
        except OSError as exc:
            raise VectorStoreError(
                f"Could not save index manifest {self.manifest_path}: {exc}"
            ) from exc

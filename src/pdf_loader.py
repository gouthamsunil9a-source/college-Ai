"""PDF discovery, extraction, and document-level diagnostics."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)


class PDFProcessingError(RuntimeError):
    """Raised when no usable PDF text can be loaded."""


@dataclass(frozen=True)
class LoadedPDFs:
    """Extracted page documents and fingerprints for successfully parsed PDFs."""

    documents: list[Document]
    source_fingerprints: dict[str, str]
    pdf_count: int
    page_count: int
    file_size_bytes: int
    unchanged: bool = False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_pdf_documents(
    pdf_dir: Path,
    should_skip: Callable[[str, str], bool] | None = None,
    source_paths: set[str] | None = None,
) -> Iterator[LoadedPDFs]:
    """Yield extracted pages one PDF at a time to bound collection memory.

    Unreadable files are logged and skipped so one damaged PDF does not prevent
    the rest of the collection from being indexed.
    """
    if not pdf_dir.is_dir():
        raise PDFProcessingError(f"PDF directory does not exist: {pdf_dir}")

    pdf_files = sorted(
        (
            path
            for path in pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
            and (
                source_paths is None
                or path.relative_to(pdf_dir).as_posix() in source_paths
            )
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    if not pdf_files:
        raise PDFProcessingError(f"No PDF files were found in {pdf_dir}.")

    readable_pdfs = 0
    for pdf_path in pdf_files:
        relative_path = pdf_path.relative_to(pdf_dir).as_posix()
        try:
            fingerprint = _file_sha256(pdf_path)
            if should_skip and should_skip(relative_path, fingerprint):
                readable_pdfs += 1
                logger.info("Unchanged PDF; skipping extraction: %s", relative_path)
                yield LoadedPDFs(
                    documents=[],
                    source_fingerprints={relative_path: fingerprint},
                    pdf_count=1,
                    page_count=0,
                    file_size_bytes=pdf_path.stat().st_size,
                    unchanged=True,
                )
                continue
            reader = PdfReader(str(pdf_path), strict=False)
            if reader.is_encrypted and not reader.decrypt(""):
                logger.warning("Skipping password-protected PDF: %s", relative_path)
                continue

            documents: list[Document] = []
            page_count = len(reader.pages)
            extracted_pages = 0
            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    text = (page.extract_text() or "").strip()
                except Exception:
                    logger.exception(
                        "Could not extract page %s from %s; skipping that page.",
                        page_number,
                        relative_path,
                    )
                    continue
                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "source_path": relative_path,
                            "page": page_number,
                            "fingerprint": fingerprint,
                        },
                    )
                )
                extracted_pages += 1

            if extracted_pages == 0:
                logger.warning(
                    "PDF contains no extractable text (possibly scanned): %s",
                    relative_path,
                )
            else:
                logger.info(
                    "Loaded %s: %s/%s pages contain text.",
                    relative_path,
                    extracted_pages,
                    page_count,
                )
            readable_pdfs += 1
            yield LoadedPDFs(
                documents=documents,
                source_fingerprints={relative_path: fingerprint},
                pdf_count=1,
                page_count=page_count,
                file_size_bytes=pdf_path.stat().st_size,
            )
        except Exception:
            logger.exception("Could not process PDF %s; skipping it.", relative_path)

    if not readable_pdfs:
        raise PDFProcessingError(
            f"No readable PDF content was found in {len(pdf_files)} PDF file(s) "
            f"in {pdf_dir}. "
            "Check the logs for encrypted, damaged, or image-only PDFs."
        )


def load_pdf_documents(pdf_dir: Path) -> LoadedPDFs:
    """Load every PDF into memory; use ``iter_pdf_documents`` for large collections."""
    documents: list[Document] = []
    source_fingerprints: dict[str, str] = {}
    pdf_count = 0
    page_count = 0
    file_size_bytes = 0
    for corpus in iter_pdf_documents(pdf_dir):
        documents.extend(corpus.documents)
        source_fingerprints.update(corpus.source_fingerprints)
        pdf_count += corpus.pdf_count
        page_count += corpus.page_count
        file_size_bytes += corpus.file_size_bytes
    logger.info(
        "Extracted text from %s page(s) across %s readable PDF(s).",
        len(documents),
        pdf_count,
    )
    return LoadedPDFs(
        documents=documents,
        source_fingerprints=source_fingerprints,
        pdf_count=pdf_count,
        page_count=page_count,
        file_size_bytes=file_size_bytes,
    )

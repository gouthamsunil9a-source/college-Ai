"""Build or update the configured persistent vector database."""

from __future__ import annotations

import argparse
import logging

from src.config import configure_logging, load_settings
from src.embeddings import create_embeddings
from src.pdf_loader import PDFProcessingError, iter_pdf_documents
from src.text_splitter import split_documents
from src.vector_store import VectorStoreError, VectorStoreManager

logger = logging.getLogger(__name__)


def main() -> int:
    """Build the index, update changed PDFs, or remove one indexed PDF."""
    parser = argparse.ArgumentParser(
        description="Build or update the local college PDF index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index unchanged source PDFs.",
    )
    parser.add_argument(
        "--delete",
        metavar="SOURCE",
        help="Delete a PDF by filename or relative path.",
    )
    arguments = parser.parse_args()

    try:
        settings = load_settings()
        configure_logging(settings.log_file)
        manager = VectorStoreManager(settings, create_embeddings(settings))
        manager.load()
        if arguments.delete:
            if manager.delete_document(arguments.delete):
                logger.info("Deleted indexed PDF: %s", arguments.delete)
            else:
                logger.info("No indexed PDF matched: %s", arguments.delete)
            return 0

        added = 0
        skipped = 0
        should_skip = None if arguments.force else manager.is_source_unchanged
        for corpus in iter_pdf_documents(settings.pdf_dir, should_skip=should_skip):
            if corpus.unchanged:
                skipped += 1
                continue
            chunks = split_documents(
                corpus.documents,
                settings.chunk_size,
                settings.chunk_overlap,
            )
            added_for_pdf, skipped_for_pdf = manager.index_documents(
                chunks,
                source_fingerprints=corpus.source_fingerprints,
                force=arguments.force,
            )
            added += added_for_pdf
            skipped += skipped_for_pdf
        logger.info(
            "Index update complete: %s new chunks; %s unchanged PDF(s) skipped.",
            added,
            skipped,
        )
        return 0
    except (PDFProcessingError, VectorStoreError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

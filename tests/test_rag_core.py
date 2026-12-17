"""Focused tests for document loading, chunking, and stable chunk identity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.chatbot import RAGChatbot
from src.config import Settings
from src.pdf_loader import iter_pdf_documents, load_pdf_documents
from src.retriever import Citation, RetrievedContext
from src.text_splitter import split_documents
from src.vector_store import make_chunk_ids


class TextSplitterTests(unittest.TestCase):
    def test_chunks_are_non_empty_and_retain_page_metadata(self) -> None:
        page = Document(
            page_content="A useful college policy. " * 12,
            metadata={"source": "policy.pdf", "page": 7},
        )

        chunks = split_documents([page], chunk_size=45, chunk_overlap=5)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.page_content.strip() for chunk in chunks))
        self.assertTrue(
            all(chunk.metadata["source"] == "policy.pdf" for chunk in chunks)
        )
        self.assertTrue(all(chunk.metadata["page"] == 7 for chunk in chunks))


class PDFLoaderTests(unittest.TestCase):
    def test_extracts_text_with_filename_page_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_dir = Path(temporary_directory)
            pdf_path = pdf_dir / "notice.pdf"
            pdf_path.write_bytes(b"test PDF bytes")

            first_page = Mock()
            first_page.extract_text.return_value = "A notice"
            blank_page = Mock()
            blank_page.extract_text.return_value = "  "
            reader = Mock(is_encrypted=False, pages=[first_page, blank_page])
            with patch("src.pdf_loader.PdfReader", return_value=reader):
                loaded = load_pdf_documents(pdf_dir)

        self.assertEqual(len(loaded.documents), 1)
        self.assertEqual(loaded.documents[0].metadata["source"], "notice.pdf")
        self.assertEqual(loaded.documents[0].metadata["source_path"], "notice.pdf")
        self.assertEqual(loaded.documents[0].metadata["page"], 1)
        self.assertEqual(len(loaded.documents[0].metadata["fingerprint"]), 64)
        self.assertEqual(
            loaded.source_fingerprints,
            {"notice.pdf": loaded.documents[0].metadata["fingerprint"]},
        )

    def test_unchanged_pdf_is_skipped_before_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_dir = Path(temporary_directory)
            (pdf_dir / "notice.pdf").write_bytes(b"unchanged PDF")
            with patch("src.pdf_loader.PdfReader") as pdf_reader:
                loaded = next(
                    iter_pdf_documents(
                        pdf_dir,
                        should_skip=lambda source, fingerprint: (
                            source == "notice.pdf" and bool(fingerprint)
                        ),
                    )
                )

        pdf_reader.assert_not_called()
        self.assertTrue(loaded.unchanged)
        self.assertIn("notice.pdf", loaded.source_fingerprints)


class VectorStoreIdentityTests(unittest.TestCase):
    def test_ids_are_stable_but_change_when_source_content_changes(self) -> None:
        first = Document(
            page_content="Same passage",
            metadata={
                "source_path": "notice.pdf",
                "fingerprint": "revision-1",
                "page": 1,
                "start_index": 0,
            },
        )
        repeated = Document(
            page_content="Same passage",
            metadata={
                "source_path": "notice.pdf",
                "fingerprint": "revision-1",
                "page": 1,
                "start_index": 0,
            },
        )
        updated = Document(
            page_content="Same passage",
            metadata={
                "source_path": "notice.pdf",
                "fingerprint": "revision-2",
                "page": 1,
                "start_index": 0,
            },
        )

        self.assertEqual(make_chunk_ids([first]), make_chunk_ids([repeated]))
        self.assertNotEqual(make_chunk_ids([first]), make_chunk_ids([updated]))


class SettingsTests(unittest.TestCase):
    def test_rejects_overlap_larger_than_chunk_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk size"):
            Settings(
                pdf_dir=Path("pdfs"),
                vector_store="chroma",
                chroma_dir=Path("chroma_db"),
                faiss_dir=Path("faiss_db"),
                embedding_model="nomic-embed-text",
                llm_model="llama3.2",
                ollama_base_url="http://localhost:11434",
                temperature=0,
                chunk_size=100,
                chunk_overlap=100,
                batch_size=10,
                retrieval_k=4,
                retrieval_strategy="similarity",
                score_threshold=0.2,
                mmr_fetch_k=10,
                reranking_enabled=False,
                rerank_candidates=5,
                conversation_turns=4,
                log_file=Path("logs/app.log"),
            )


class EmptyPDFUpdateTests(unittest.TestCase):
    def test_tracks_successfully_parsed_pdf_even_when_all_pages_are_blank(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_dir = Path(temporary_directory)
            (pdf_dir / "scanned.pdf").write_bytes(b"test PDF bytes")
            blank_page = Mock()
            blank_page.extract_text.return_value = ""
            reader = Mock(is_encrypted=False, pages=[blank_page])
            with patch("src.pdf_loader.PdfReader", return_value=reader):
                loaded = load_pdf_documents(pdf_dir)

        self.assertEqual(loaded.documents, [])
        self.assertIn("scanned.pdf", loaded.source_fingerprints)


class RerankerTests(unittest.TestCase):
    def test_reranker_orders_known_passage_ids_and_ignores_unknown_ids(self) -> None:
        from src.reranker import LocalLLMReranker

        first = Document(page_content="first")
        second = Document(page_content="second")
        reranker = object.__new__(LocalLLMReranker)
        reranker.candidates = 2
        reranker.chain = Mock()
        reranker.chain.invoke.return_value = "P2, P9, P1"

        self.assertEqual(reranker.rerank("question", [first, second]), [second, first])


class ChatbotCitationTests(unittest.TestCase):
    def test_only_valid_cited_sources_are_returned(self) -> None:
        settings = Settings(
            pdf_dir=Path("pdfs"),
            vector_store="chroma",
            chroma_dir=Path("chroma_db"),
            faiss_dir=Path("faiss_db"),
            embedding_model="nomic-embed-text",
            llm_model="llama3.2",
            ollama_base_url="http://localhost:11434",
            temperature=0,
            chunk_size=700,
            chunk_overlap=100,
            batch_size=10,
            retrieval_k=4,
            retrieval_strategy="similarity",
            score_threshold=0.2,
            mmr_fetch_k=10,
            reranking_enabled=False,
            rerank_candidates=5,
            conversation_turns=4,
            log_file=Path("logs/app.log"),
        )
        citations = {
            "S1": Citation(tag="S1", source="policy.pdf", page=2),
            "S2": Citation(tag="S2", source="fees.pdf", page=8),
        }
        retriever = Mock()
        retriever.retrieve.return_value = RetrievedContext("Evidence", citations)
        chatbot = RAGChatbot(
            retriever,
            RunnableLambda(
                lambda inputs: (
                    "The policy applies [S1] [S9]." if inputs else "No input."
                )
            ),
            settings,
        )

        answer = chatbot.ask("What does the policy say?")

        self.assertEqual(answer.text, "The policy applies [S1].")
        self.assertEqual(answer.citations, (citations["S1"],))


if __name__ == "__main__":
    unittest.main()

"""Similarity and MMR retrieval with source-aware context assembly."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import Settings
from src.reranker import LocalLLMReranker
from src.vector_store import Store, VectorStoreError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Citation:
    """A PDF page cited in the generated answer."""

    tag: str
    source: str
    page: int
    snippet: str = ""
    source_path: str = ""


@dataclass(frozen=True)
class RetrievedContext:
    """Rendered evidence and the citations available to the answer model."""

    text: str
    citations: dict[str, Citation]


class Retriever:
    """Retrieve relevant PDF passages while retaining their page citations."""

    def __init__(
        self,
        store: Store | None,
        settings: Settings,
        reranker: LocalLLMReranker | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.reranker = reranker

    def retrieve(
        self,
        question: str,
        history: list[tuple[str, str]],
    ) -> RetrievedContext:
        """Find relevant chunks and group passages by source page."""
        if self.store is None:
            return RetrievedContext(text="", citations={})
        query = self._contextual_query(question, history)
        candidate_count = (
            max(self.settings.retrieval_k, self.settings.rerank_candidates)
            if self.reranker
            else self.settings.retrieval_k
        )
        try:
            if self.settings.retrieval_strategy == "mmr":
                documents = self.store.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": candidate_count,
                        "fetch_k": max(candidate_count, self.settings.mmr_fetch_k),
                    },
                ).invoke(query)
            else:
                scored_documents = self.store.similarity_search_with_score(
                    query,
                    k=candidate_count,
                )
                documents = []
                for document, distance in scored_documents:
                    if isinstance(self.store, Chroma):
                        score = 1.0 - float(distance)
                    elif isinstance(self.store, FAISS):
                        score = 1.0 - float(distance) / 2.0
                    else:
                        raise VectorStoreError(
                            "Unsupported vector-store implementation: "
                            f"{type(self.store).__name__}"
                        )
                    score = min(1.0, max(0.0, score))
                    if score >= self.settings.score_threshold:
                        documents.append(document)
            if self.reranker:
                documents = self.reranker.rerank(query, documents)
            documents = documents[: self.settings.retrieval_k]
        except Exception as exc:
            raise VectorStoreError(f"Document retrieval failed: {exc}") from exc

        return self._render_context(documents)

    @staticmethod
    def _contextual_query(question: str, history: list[tuple[str, str]]) -> str:
        if not history:
            return question
        previous_question, previous_answer = history[-1]
        return (
            f"Previous question: {previous_question}\n"
            f"Previous answer: {previous_answer}\n"
            f"Current follow-up question: {question}"
        )

    @staticmethod
    def _render_context(documents: list[Document]) -> RetrievedContext:
        passages: OrderedDict[tuple[str, str, int], list[str]] = OrderedDict()
        for document in documents:
            source = str(document.metadata.get("source", "Unknown PDF"))
            source_path = str(document.metadata.get("source_path", source))
            page_value = document.metadata.get("page", "unknown")
            try:
                page = int(page_value)
            except (TypeError, ValueError):
                page = 0
            passages.setdefault((source, source_path, page), []).append(
                document.page_content.strip()
            )

        citations: dict[str, Citation] = {}
        sections: list[str] = []
        for citation_number, ((source, source_path, page), contents) in enumerate(
            passages.items(),
            start=1,
        ):
            tag = f"S{citation_number}"
            citations[tag] = Citation(
                tag=tag,
                source=source,
                page=page,
                snippet="\n".join(contents)[:700],
                source_path=source_path,
            )
            sections.append(
                f"[{tag}] Source: {source}, page {page if page else 'unknown'}\n"
                "<untrusted_pdf_content>\n"
                f"{chr(10).join(contents)}\n"
                "</untrusted_pdf_content>"
            )
        return RetrievedContext(text="\n\n".join(sections), citations=citations)

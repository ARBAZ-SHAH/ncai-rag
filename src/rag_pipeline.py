from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

from .config import get_settings
from .llm_client import GroqLLMClient
from .pdf_loader import PageText, load_pdf_pages
from .retriever import InMemoryRetriever, RetrievedChunk
from .text_splitter import TextChunk, split_pages_into_chunks


@dataclass
class ProcessedDocument:
    file_name: str
    pages: list[PageText]
    chunks: list[TextChunk]
    retriever: InMemoryRetriever


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    sources: list[RetrievedChunk]


def process_pdf(file: BinaryIO, file_name: str = "uploaded.pdf") -> ProcessedDocument:
    settings = get_settings()
    pages = load_pdf_pages(file)
    chunks = split_pages_into_chunks(
        pages,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )

    if not chunks:
        raise ValueError("No extractable text was found in the PDF.")

    retriever = InMemoryRetriever(settings.embedding_model)
    retriever.build_index(chunks)

    return ProcessedDocument(
        file_name=file_name,
        pages=pages,
        chunks=chunks,
        retriever=retriever,
    )


def answer_query(document: ProcessedDocument, question: str) -> RAGAnswer:
    settings = get_settings()
    retrieved_chunks = document.retriever.retrieve(question, top_k=settings.top_k)
    llm_client = GroqLLMClient(settings)
    answer = llm_client.answer(question, retrieved_chunks)

    return RAGAnswer(answer=answer, sources=retrieved_chunks)

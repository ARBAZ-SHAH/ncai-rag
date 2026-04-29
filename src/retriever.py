from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .text_splitter import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: TextChunk
    score: float


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


class InMemoryRetriever:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.model = _load_embedding_model(model_name)
        self.chunks: list[TextChunk] = []
        self.embeddings: Any | None = None

    def build_index(self, chunks: list[TextChunk]) -> None:
        if not chunks:
            raise ValueError("No text chunks were created from this PDF.")

        self.chunks = chunks
        self.embeddings = self.model.encode(
            [chunk.text for chunk in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Question cannot be empty.")
        if self.embeddings is None or not self.chunks:
            raise ValueError("The retrieval index has not been built yet.")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = cosine_similarity(query_embedding, self.embeddings)[0]

        limited_top_k = max(1, min(top_k, len(self.chunks)))
        ranked_indices = scores.argsort()[::-1][:limited_top_k]

        return [
            RetrievedChunk(chunk=self.chunks[index], score=float(scores[index]))
            for index in ranked_indices
        ]

from __future__ import annotations

from collections.abc import Sequence

from groq import Groq

from .config import Settings, get_settings
from .retriever import RetrievedChunk


INSUFFICIENT_CONTEXT_RESPONSE = (
    "The uploaded document does not provide enough information to answer this question."
)


SYSTEM_PROMPT = f"""
You are a careful RAG assistant for a PDF question-answering app.
Answer the user's question using only the provided context chunks.
Do not use outside knowledge, assumptions, or guesses.
If the answer is not clearly supported by the context, respond exactly:
{INSUFFICIENT_CONTEXT_RESPONSE}
Keep the answer concise and mention page numbers when they are useful.
""".strip()


class GroqLLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to your environment first.")

        self.client = Groq(api_key=self.settings.groq_api_key)

    def answer(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> str:
        if not retrieved_chunks:
            return INSUFFICIENT_CONTEXT_RESPONSE

        context = self._format_context(retrieved_chunks)
        user_prompt = f"""
Context chunks:
{context}

Question:
{question}

Answer:
""".strip()

        completion = self.client.chat.completions.create(
            model=self.settings.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )

        answer = completion.choices[0].message.content
        return (answer or INSUFFICIENT_CONTEXT_RESPONSE).strip()

    @staticmethod
    def _format_context(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
        formatted_chunks = []
        for index, item in enumerate(retrieved_chunks, start=1):
            formatted_chunks.append(
                "\n".join(
                    [
                        f"[Source {index} | Page {item.chunk.page_number} | Similarity {item.score:.3f}]",
                        item.chunk.text,
                    ]
                )
            )

        return "\n\n".join(formatted_chunks)

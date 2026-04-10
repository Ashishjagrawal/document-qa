"""
qa_engine.py

Orchestrates the full RAG pipeline:
  1. Retrieve the most relevant chunks from the vector store.
  2. Build a grounded prompt with those chunks as context.
  3. Stream a cited answer from gpt-4o-mini.

The engine is stateless — chat history is passed in on every call so the
caller (Streamlit session state) owns the source of truth.
"""

from typing import Any, Generator

from openai import OpenAI

from core.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_CHAT_MODEL = "gpt-4o-mini"

_SYSTEM_PROMPT = """\
You are a precise, helpful assistant that answers questions based solely on
the document excerpts provided in each message.

Rules:
- Ground every claim in the supplied context.
- When you use information from a specific excerpt, cite it inline using
  the format: [Source: <filename>, Page <n>].
- If the answer cannot be found in the provided context, say so clearly
  — never fabricate or infer information beyond what is given.
- Be concise and direct.
"""


# ---------------------------------------------------------------------------
# QAEngine
# ---------------------------------------------------------------------------


class QAEngine:
    """
    Retrieval-Augmented Generation engine that streams cited answers.

    Usage:
        engine = QAEngine(openai_client, vector_store)
        token_stream, sources = engine.answer(question, chat_history)
        full_text = st.write_stream(token_stream)
    """

    def __init__(self, openai_client: OpenAI, vector_store: VectorStore) -> None:
        self._openai = openai_client
        self._store = vector_store

    def answer(
        self,
        question: str,
        chat_history: list[dict[str, str]],
    ) -> tuple[Generator[str, None, None], list[dict[str, Any]]]:
        """
        Answer *question* using RAG and return a streaming response.

        Args:
            question:     The current user question.
            chat_history: Previous conversation turns as a list of
                          {"role": "user"|"assistant", "content": "…"} dicts.
                          Should NOT include the current question.

        Returns:
            A tuple of:
              - Generator[str] that yields response tokens as they arrive.
              - List of source chunk dicts {"text", "source", "page"} used
                as context (for rendering citations in the UI).
        """
        source_chunks = self._store.query(question)
        context_block = _build_context(source_chunks)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            # Include prior turns so the model can handle follow-up questions.
            *chat_history,
            {
                "role": "user",
                "content": (
                    f"Document excerpts:\n\n{context_block}\n\n"
                    f"Question: {question}"
                ),
            },
        ]

        stream = self._openai.chat.completions.create(
            model=_CHAT_MODEL,
            messages=messages,
            stream=True,
            temperature=0.2,  # low temperature keeps answers factual and stable
        )

        return _token_generator(stream), source_chunks


# ---------------------------------------------------------------------------
# Module-level helpers (pure functions, no dependencies on class state)
# ---------------------------------------------------------------------------


def _build_context(chunks: list[dict[str, Any]]) -> str:
    """
    Format retrieved chunks into a numbered, labelled context block to
    include in the prompt.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[{i}] Source: {chunk['source']}, Page {chunk['page']}"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(parts)


def _token_generator(stream) -> Generator[str, None, None]:
    """Yield text tokens one-by-one from an OpenAI streaming completion."""
    for event in stream:
        delta = event.choices[0].delta
        if delta.content:
            yield delta.content

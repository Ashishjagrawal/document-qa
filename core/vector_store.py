"""
vector_store.py

Wraps an ephemeral (in-memory) ChromaDB collection for storing embedded
document chunks and performing nearest-neighbour similarity retrieval.

The store is intentionally ephemeral — it lives only for the duration of
the Streamlit session and is re-built whenever the user uploads new files.
This keeps the implementation simple and avoids stale-data edge cases.
"""

import uuid
from typing import Any

import chromadb
from openai import OpenAI

from core.document_processor import Chunk


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_EMBEDDING_MODEL = "text-embedding-3-small"
_COLLECTION_NAME = "documents"
_TOP_K = 5           # number of chunks returned per similarity query
_EMBED_BATCH = 100   # max texts per OpenAI Embeddings API call


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


class VectorStore:
    """
    In-memory ChromaDB collection paired with the OpenAI Embeddings API.

    Lifecycle:
        store = VectorStore(openai_client)
        store.add_chunks(chunks)          # embed & index
        results = store.query("…")        # retrieve
    """

    def __init__(self, openai_client: OpenAI) -> None:
        self._openai = openai_client
        # EphemeralClient keeps all data in memory — no disk I/O, no cleanup needed.
        self._chroma = chromadb.EphemeralClient()
        # Use a unique collection name per instance so that re-indexing (creating
        # a second VectorStore in the same process) never collides with a previous
        # collection that still exists in ChromaDB's in-process storage.
        collection_name = f"{_COLLECTION_NAME}_{uuid.uuid4().hex}"
        self._collection = self._chroma.create_collection(
            name=collection_name,
            # Cosine distance is well-suited to normalised embedding vectors.
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """
        Embed *chunks* via the OpenAI Embeddings API (in batches) and
        upsert them into the ChromaDB collection with source metadata.

        Batching prevents hitting the API's per-request token limits.
        """
        for i in range(0, len(chunks), _EMBED_BATCH):
            batch = chunks[i : i + _EMBED_BATCH]
            embeddings = self._embed([c.text for c in batch])

            self._collection.add(
                ids=[str(uuid.uuid4()) for _ in batch],
                embeddings=embeddings,
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "source": c.source,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch
                ],
            )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def query(self, question: str) -> list[dict[str, Any]]:
        """
        Return the top-k most semantically similar chunks for *question*.

        Each result is a dict with keys:
            text   (str)  – the chunk text
            source (str)  – filename the chunk came from
            page   (int)  – 1-based page number
        """
        total = self._collection.count()
        if total == 0:
            return []

        question_embedding = self._embed([question])[0]

        results = self._collection.query(
            query_embeddings=[question_embedding],
            n_results=min(_TOP_K, total),
            include=["documents", "metadatas"],
        )

        return [
            {
                "text": doc,
                "source": meta["source"],
                "page": int(meta["page"]),
            }
            for doc, meta in zip(
                results["documents"][0], results["metadatas"][0]
            )
        ]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """
        Call the OpenAI Embeddings API for *texts* and return raw float
        vectors in the same order.
        """
        response = self._openai.embeddings.create(
            model=_EMBEDDING_MODEL,
            input=texts,
        )
        # The API returns embeddings in the same order as the input.
        return [item.embedding for item in response.data]

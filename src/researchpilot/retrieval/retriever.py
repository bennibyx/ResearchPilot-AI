"""Natural-language question retrieval over stored research papers."""

from collections.abc import Sequence

from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.vector_store import (
    ChromaVectorStore,
    RetrievedChunk,
)


class ResearchRetriever:
    """Convert research questions into embeddings and retrieve evidence."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant evidence, optionally restricted to selected papers."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string")
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if document_ids is not None:
            if isinstance(document_ids, (str, bytes)) or not isinstance(
                document_ids, Sequence
            ):
                raise TypeError("document_ids must be a sequence of strings")
            if not document_ids:
                return []
            if any(not isinstance(item, str) for item in document_ids):
                raise TypeError("Every document ID must be a string")
            if any(not item.strip() for item in document_ids):
                raise ValueError("Document IDs cannot be empty")
            if len(document_ids) != len(set(document_ids)):
                raise ValueError("Document IDs must be unique")

        if self.vector_store.count() == 0:
            return []

        stored_model = self.vector_store.embedding_model
        query_model = self.embedding_service.model_name

        if stored_model != query_model:
            raise ValueError(
                "Query and document embedding models must match: "
                f"stored={stored_model!r}, query={query_model!r}"
            )

        query_embedding = self.embedding_service.embed_text(question)

        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids,
        )

"""Natural-language question retrieval over stored research papers."""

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
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant evidence for a research question."""

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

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
        )

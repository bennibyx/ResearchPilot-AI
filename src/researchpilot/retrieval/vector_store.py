"""Persistent vector storage and semantic search using ChromaDB."""

import hashlib
import json
from math import isfinite
from pathlib import Path

import chromadb
from pydantic import BaseModel, ConfigDict, Field

from researchpilot.retrieval.pipeline import DocumentProcessingResult


DEFAULT_COLLECTION_NAME = "researchpilot_chunks"
DEFAULT_PERSIST_DIRECTORY = Path("data/chroma")


class RetrievedChunk(BaseModel):
    """A retrieved passage with its original PDF source information."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    chunk_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    embedding_model: str
    distance: float | None = None

    title: str | None = None
    author: str | None = None

    section_title: str | None = None


class ChromaVectorStore:
    """Store and retrieve embedded research-paper chunks."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty")

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def create_document_id(
        result: DocumentProcessingResult,
    ) -> str:
        """Create a deterministic ID from the filename and extracted pages."""

        identity = {
            "file_name": result.document.file_name,
            "pages": [
                {
                    "page_number": page.page_number,
                    "text": page.text,
                }
                for page in result.document.pages
            ],
        }

        canonical_content = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            canonical_content.encode("utf-8")
        ).hexdigest()

    @property
    def embedding_model(self) -> str | None:
        """Return the embedding model used by stored chunks."""
        if self.collection.count() == 0:
            return None

        response = self.collection.get(
            limit=1,
            include=["metadatas"],
        )

        metadatas = response["metadatas"] or []

        if not metadatas:
            return None

        return metadatas[0].get("embedding_model")

    def add_document(
        self,
        result: DocumentProcessingResult,
    ) -> str:
        """Persist all embedded chunks belonging to one document."""

        document_id = self.create_document_id(result)

        if not result.chunks:
            return document_id

        stored_model = self.embedding_model

        if stored_model is not None and stored_model != result.embedding_model:
            raise ValueError(
                "Cannot mix embedding models in one collection: "
                f"stored={stored_model!r}, received={result.embedding_model!r}"
            )

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for item in result.chunks:
            chunk = item.chunk

            # Do not use the filename-based chunk_id as the database ID:
            # two different PDFs can have the same filename.
            vector_id = (
                f"{document_id}:page-{chunk.page_number}"
                f":chunk-{chunk.chunk_index}"
            )

            metadata: dict[str, str | int | float | bool] = {
                "document_id": document_id,
                "file_name": result.document.file_name,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "embedding_model": result.embedding_model,
            }

            if chunk.section_title:
                metadata["section_title"] = chunk.section_title

            title = result.document.metadata.title
            author = result.document.metadata.author

            if title:
                metadata["title"] = title

            if author:
                metadata["author"] = author

            ids.append(vector_id)
            embeddings.append(item.embedding)
            documents.append(chunk.text)
            metadatas.append(metadata)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        return document_id

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Find the nearest stored chunks to a query embedding."""

        if not query_embedding:
            raise ValueError("Query embedding cannot be empty")

        if not all(isfinite(value) for value in query_embedding):
            raise ValueError("Query embedding values must all be finite")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        total_chunks = self.collection.count()

        if total_chunks == 0:
            return []

        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
            include=["documents", "metadatas", "distances"],
        )

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        results: list[RetrievedChunk] = []

        for vector_id, text, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
            strict=True,
        ):
            if text is None or metadata is None or distance is None:
                continue

            results.append(
                RetrievedChunk(
                    document_id=str(metadata["document_id"]),
                    chunk_id=str(vector_id),
                    document_name=str(metadata["file_name"]),
                    page_number=int(metadata["page_number"]),
                    chunk_index=int(metadata["chunk_index"]),
                    text=text,
                    start_char=int(metadata["start_char"]),
                    end_char=int(metadata["end_char"]),
                    embedding_model=str(metadata["embedding_model"]),
                    distance=float(distance),
                    title=metadata.get("title"),
                    author=metadata.get("author"),
                    section_title=metadata.get("section_title"),
                )
            )

        return results

    def get_all_chunks(self) -> list[RetrievedChunk]:
        """Return all stored chunks with their original source metadata."""
        response = self.collection.get(
            include=["documents", "metadatas"],
        )

        results: list[RetrievedChunk] = []

        for vector_id, text, metadata in zip(
            response["ids"],
            response["documents"] or [],
            response["metadatas"] or [],
            strict=True,
        ):
            if text is None or metadata is None:
                continue

            results.append(
                RetrievedChunk(
                    document_id=str(metadata["document_id"]),
                    chunk_id=str(vector_id),
                    document_name=str(metadata["file_name"]),
                    page_number=int(metadata["page_number"]),
                    chunk_index=int(metadata["chunk_index"]),
                    text=text,
                    start_char=int(metadata["start_char"]),
                    end_char=int(metadata["end_char"]),
                    embedding_model=str(metadata["embedding_model"]),
                    distance=None,
                    title=metadata.get("title"),
                    author=metadata.get("author"),
                    section_title=metadata.get("section_title"),
                )
            )

        return results

    def delete_document(self, document_id: str) -> None:
        """Delete every stored chunk belonging to a document."""

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty")

        self.collection.delete(
            where={"document_id": document_id}
        )

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()

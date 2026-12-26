from math import isfinite
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from researchpilot.ingestion.models import (
    DocumentQualityReport,
    IngestedDocument,
)
from researchpilot.ingestion.pdf_reader import extract_pdf
from researchpilot.retrieval.chunking import DocumentChunker, TextChunk
from researchpilot.retrieval.embeddings import EmbeddingService


class EmbeddedChunk(BaseModel):
    """A text chunk paired with its embedding vector."""

    model_config = ConfigDict(frozen=True)

    chunk: TextChunk
    embedding: list[float] = Field(min_length=1)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, values: list[float]) -> list[float]:
        if not all(isfinite(value) for value in values):
            raise ValueError("Embedding values must all be finite")
        return values


class DocumentProcessingResult(BaseModel):
    """Structured output from the PDF-to-embeddings pipeline."""

    document: IngestedDocument
    quality_report: DocumentQualityReport
    chunks: list[EmbeddedChunk]
    embedding_model: str = Field(min_length=1)

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Embedding model name cannot be empty")
        return value

    @model_validator(mode="after")
    def validate_result(self):
        if self.quality_report.total_pages != self.document.page_count:
            raise ValueError(
                "Quality report page count must match the document"
            )

        dimensions = {len(item.embedding) for item in self.chunks}
        if len(dimensions) > 1:
            raise ValueError(
                "All chunk embeddings must have the same dimension"
            )

        pages_by_number = {
            page.page_number: page for page in self.document.pages
        }

        for item in self.chunks:
            chunk = item.chunk

            if chunk.document_name != self.document.file_name:
                raise ValueError(
                    "Every chunk must belong to the processed document"
                )

            page = pages_by_number.get(chunk.page_number)

            if page is None:
                raise ValueError(
                    "Chunk page number cannot exceed the document page count"
                )

            if chunk.content_type == "text":
                if not page.has_text:
                    raise ValueError(
                        "Text chunks must reference pages containing extracted text"
                    )
            elif chunk.content_type == "table":
                matching_table = next(
                    (
                        table
                        for index, table in enumerate(page.tables)
                        if chunk.table_id
                        == (
                            f"{self.document.file_name}:"
                            f"page-{page.page_number}:table-{index}"
                        )
                    ),
                    None,
                )

                if matching_table is None:
                    raise ValueError(
                        "Table chunks must reference a table extracted from the same page"
                    )

                if (
                    chunk.table_row_start is None
                    or chunk.table_row_end is None
                    or chunk.table_row_start >= chunk.table_row_end
                    or chunk.table_row_end > matching_table.row_count
                ):
                    raise ValueError(
                        "Table chunk row range must be valid for the extracted table"
                    )

                if chunk.table_column_count != matching_table.column_count:
                    raise ValueError(
                        "Table chunk column count must match the extracted table"
                    )

        return self


class DocumentProcessingPipeline:
    """Coordinate PDF extraction, chunking, and embedding generation."""

    def __init__(
        self,
        chunker: DocumentChunker | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.chunker = chunker or DocumentChunker()
        self.embedding_service = embedding_service or EmbeddingService()

    def process_pdf(
        self,
        pdf_path: str | Path,
    ) -> DocumentProcessingResult:
        """Extract, chunk, and embed a PDF document."""
        document = extract_pdf(pdf_path)
        return self.process_document(document)

    def process_document(
        self,
        document: IngestedDocument,
    ) -> DocumentProcessingResult:
        """Process an already extracted document."""
        text_chunks = self.chunker.chunk_document(document)

        vectors = self.embedding_service.embed_texts(
            [chunk.text for chunk in text_chunks]
        )

        if len(vectors) != len(text_chunks):
            raise ValueError(
                "The number of embeddings must match the number of chunks"
            )

        embedded_chunks = [
            EmbeddedChunk(chunk=chunk, embedding=vector)
            for chunk, vector in zip(text_chunks, vectors, strict=True)
        ]

        return DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=embedded_chunks,
            embedding_model=self.embedding_service.model_name,
        )

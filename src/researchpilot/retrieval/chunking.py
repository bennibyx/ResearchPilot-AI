from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.ingestion.models import IngestedDocument


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


class TextChunk(BaseModel):
    """A text passage linked to its original PDF page and character offsets."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")

        if len(self.text) != self.end_char - self.start_char:
            raise ValueError("Character offsets must match the chunk text length")

        return self


class DocumentChunker:
    """Split extracted PDF pages into overlapping, traceable text chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")

        if type(chunk_overlap) is not int or chunk_overlap < 0:
            raise ValueError("chunk_overlap must be a non-negative integer")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _find_boundary(
        self,
        text: str,
        start: int,
        hard_end: int,
    ) -> int:
        """Prefer sentence or word boundaries near the end of a chunk."""

        minimum_end = start + int(self.chunk_size * 0.7)

        for separator in (". ", "? ", "! "):
            position = text.rfind(separator, minimum_end, hard_end)

            if position >= minimum_end:
                return position + 1

        for separator in ("\n", " "):
            position = text.rfind(separator, minimum_end, hard_end)

            if position >= minimum_end:
                return position

        return hard_end

    def _chunk_page(
        self,
        text: str,
        document_name: str,
        page_number: int,
    ) -> list[TextChunk]:
        """Split one page while preserving original character offsets."""

        chunks: list[TextChunk] = []
        start = 0

        while start < len(text):
            hard_end = min(start + self.chunk_size, len(text))

            if hard_end == len(text):
                end = hard_end
            else:
                end = self._find_boundary(text, start, hard_end)

            if end <= start:
                end = hard_end

            chunk_start = start
            chunk_end = end

            while chunk_start < chunk_end and text[chunk_start].isspace():
                chunk_start += 1

            while chunk_end > chunk_start and text[chunk_end - 1].isspace():
                chunk_end -= 1

            if chunk_start < chunk_end:
                chunk_index = len(chunks)

                chunks.append(
                    TextChunk(
                        chunk_id=(
                            f"{document_name}:page-{page_number}:chunk-{chunk_index}"
                        ),
                        document_name=document_name,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        text=text[chunk_start:chunk_end],
                        start_char=chunk_start,
                        end_char=chunk_end,
                    )
                )

            if end >= len(text):
                break

            next_start = max(start + 1, end - self.chunk_overlap)

            while next_start < len(text) and text[next_start].isspace():
                next_start += 1

            start = next_start

        return chunks

    def chunk_document(
        self,
        document: IngestedDocument,
    ) -> list[TextChunk]:
        """Chunk every non-empty page of an ingested PDF independently."""

        chunks: list[TextChunk] = []

        for page in document.pages:
            if not page.text.strip():
                continue

            chunks.extend(
                self._chunk_page(
                    text=page.text,
                    document_name=document.file_name,
                    page_number=page.page_number,
                )
            )

        return chunks

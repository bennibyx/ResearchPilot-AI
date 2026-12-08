"""Section-aware, traceable chunking for scientific PDF documents."""

from collections import defaultdict
import re
import statistics
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.ingestion.models import IngestedDocument, PDFTextSpan


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

_NUMBERED_HEADING = re.compile(
    r"^\s*\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{0,120}$"
)

_STANDALONE_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methodology",
    "methods",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "acknowledgements",
    "acknowledgments",
    "references",
    "appendix",
}


class TextChunk(BaseModel):
    """A text passage linked to its original PDF page and section."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    section_title: str | None = None

    @model_validator(mode="after")
    def validate_offsets(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")

        if len(self.text) != self.end_char - self.start_char:
            raise ValueError(
                "Character offsets must match the chunk text length"
            )

        if self.section_title is not None and not self.section_title.strip():
            raise ValueError("section_title cannot be empty")

        return self


class DocumentChunker:
    """Split PDF pages into overlapping chunks with section metadata."""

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

    @staticmethod
    def _normalize_with_offsets(text: str) -> tuple[str, list[int]]:
        """Normalize text while retaining offsets into the original string."""
        normalized = []
        offsets = []

        for index, character in enumerate(text):
            value = unicodedata.normalize("NFKC", character).casefold()
            for item in value:
                if not item.isspace():
                    normalized.append(item)
                    offsets.append(index)

        return "".join(normalized), offsets

    @classmethod
    def _find_typographic_headings(
        cls,
        text: str,
        text_spans: list[PDFTextSpan],
    ) -> list[tuple[int, str]]:
        """Find bold, structurally plausible headings in PDF reading order."""
        grouped = defaultdict(list)
        for span in text_spans:
            grouped[(span.block_index, span.line_index)].append(span)

        entries = []
        for key in sorted(grouped):
            spans = grouped[key]
            line = "".join(span.text for span in spans).strip()
            if not line:
                continue

            is_bold = all(bool(span.font_flags & 16) for span in spans)
            font_size = max(span.font_size for span in spans)
            entries.append((key, line, is_bold, font_size))

        regular_sizes = [
            span.font_size
            for span in text_spans
            if not (span.font_flags & 16) and span.text.strip()
        ]
        body_size = statistics.median(regular_sizes) if regular_sizes else 0.0
        standalone_min_size = body_size * 1.05

        normalized_source, source_offsets = cls._normalize_with_offsets(text)
        cursor = 0
        headings = []

        number_only = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*$")
        numbered_line = re.compile(
            r"^\s*\d+(?:\.\d+)*\.?\s+[^\W\d_][^\n]{0,120}$"
        )

        index = 0
        while index < len(entries):
            key, line, is_bold, font_size = entries[index]

            if not is_bold:
                index += 1
                continue

            candidate = None
            consume_next = False

            if number_only.fullmatch(line):
                if index + 1 < len(entries):
                    next_key, next_line, next_bold, _ = entries[index + 1]
                    if (
                        next_key[0] == key[0]
                        and next_bold
                        and next_line
                        and not number_only.fullmatch(next_line)
                    ):
                        candidate = f"{line.strip()} {next_line.strip()}"
                        consume_next = True
            elif numbered_line.fullmatch(line):
                candidate = line.strip()
            elif (
                line.rstrip(":").strip().casefold()
                in _STANDALONE_HEADINGS
                and font_size >= standalone_min_size
            ):
                candidate = line.strip()

            if candidate:
                normalized_candidate, _ = cls._normalize_with_offsets(
                    candidate
                )
                position = normalized_source.find(
                    normalized_candidate,
                    cursor,
                )

                if position >= 0:
                    original_offset = source_offsets[position]
                    cursor = position + len(normalized_candidate)
                    headings.append((original_offset, candidate))

            index += 2 if consume_next else 1

        return headings

    @classmethod
    def _find_section_headings(
        cls,
        text: str,
        text_spans: list[PDFTextSpan] | None = None,
    ) -> list[tuple[int, str]]:
        """Find headings using typography when available, otherwise text."""
        if text_spans:
            return cls._find_typographic_headings(text, text_spans)

        headings = []
        current_offset = 0
        for line in text.splitlines(keepends=True):
            heading = line.strip()
            if heading:
                normalized = heading.rstrip(":").strip().lower()
                is_numbered_heading = bool(
                    _NUMBERED_HEADING.fullmatch(heading)
                )
                is_standalone_heading = normalized in _STANDALONE_HEADINGS
                if is_numbered_heading or is_standalone_heading:
                    headings.append((current_offset, heading))
            current_offset += len(line)

        return headings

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
        initial_section_title: str | None = None,
        text_spans: list[PDFTextSpan] | None = None,
    ) -> list[TextChunk]:
        """Split a page without crossing detected section boundaries."""

        chunks: list[TextChunk] = []
        headings = self._find_section_headings(text, text_spans)

        start = 0
        heading_index = 0
        current_section_title = initial_section_title

        while start < len(text):
            while (
                heading_index < len(headings)
                and headings[heading_index][0] <= start
            ):
                current_section_title = headings[heading_index][1]
                heading_index += 1

            hard_end = min(start + self.chunk_size, len(text))

            if hard_end == len(text):
                end = hard_end
            else:
                end = self._find_boundary(text, start, hard_end)

            if end <= start:
                end = hard_end

            # End the current chunk before the next section heading.
            section_boundary = (
                heading_index < len(headings)
                and start < headings[heading_index][0] < end
            )

            if section_boundary:
                end = headings[heading_index][0]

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
                            f"{document_name}:page-{page_number}:"
                            f"chunk-{chunk_index}"
                        ),
                        document_name=document_name,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        text=text[chunk_start:chunk_end],
                        start_char=chunk_start,
                        end_char=chunk_end,
                        section_title=current_section_title,
                    )
                )

            if end >= len(text):
                break

            if section_boundary:
                # Do not carry overlap across a section boundary.
                start = end
                continue

            next_start = max(start + 1, end - self.chunk_overlap)
            original_next_start = next_start

            if (
                next_start < len(text)
                and not text[next_start].isspace()
                and not text[next_start - 1].isspace()
            ):
                while next_start > start and not text[next_start - 1].isspace():
                    next_start -= 1

                if next_start == start:
                    next_start = original_next_start

            while next_start < len(text) and text[next_start].isspace():
                next_start += 1

            start = next_start

        return chunks

    def chunk_document(
        self,
        document: IngestedDocument,
    ) -> list[TextChunk]:
        """Chunk every non-empty page and preserve section context."""

        chunks: list[TextChunk] = []
        current_section_title: str | None = None

        for page in document.pages:
            if not page.text.strip():
                continue

            page_chunks = self._chunk_page(
                text=page.text,
                document_name=document.file_name,
                page_number=page.page_number,
                initial_section_title=current_section_title,
                text_spans=page.text_spans,
            )

            chunks.extend(page_chunks)

            headings = self._find_section_headings(
                page.text, page.text_spans
            )

            if headings:
                current_section_title = headings[-1][1]

        return chunks

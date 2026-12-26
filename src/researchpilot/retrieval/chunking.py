"""Section-aware, traceable chunking for scientific PDF documents."""

from collections import defaultdict
import re
import unicodedata
from typing import Literal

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
    content_type: Literal["text", "table"] = "text"
    table_id: str | None = None
    table_row_start: int | None = Field(default=None, ge=0)
    table_row_end: int | None = Field(default=None, ge=1)
    table_column_count: int | None = Field(default=None, ge=1)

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

        table_fields = (
            self.table_id,
            self.table_row_start,
            self.table_row_end,
            self.table_column_count,
        )

        if self.content_type == "text" and any(
            value is not None for value in table_fields
        ):
            raise ValueError("Text chunks cannot contain table metadata")

        if self.content_type == "table":
            if any(value is None for value in table_fields):
                raise ValueError("Table chunks require complete table metadata")
            if not self.table_id.strip():
                raise ValueError("table_id cannot be empty")
            if self.table_row_end <= self.table_row_start:
                raise ValueError("table_row_end must exceed table_row_start")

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
            bbox = (
                min(span.bbox[0] for span in spans),
                min(span.bbox[1] for span in spans),
                max(span.bbox[2] for span in spans),
                max(span.bbox[3] for span in spans),
            )
            entries.append((key, line, is_bold, bbox))

        normalized_source, source_offsets = cls._normalize_with_offsets(text)
        cursor = 0
        headings = []

        number_only = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*$")
        numbered_line = re.compile(
            r"^\s*\d+(?:\.\d+)*\.?\s+[^\W\d_][^\n]{0,120}$"
        )
        lettered_marker = re.compile(r"^[A-Z]$")

        index = 0
        while index < len(entries):
            key, line, is_bold, bbox = entries[index]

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

            elif lettered_marker.fullmatch(line):
                if index + 1 < len(entries):
                    next_key, next_line, next_bold, next_bbox = (
                        entries[index + 1]
                    )
                    marker_center_y = (bbox[1] + bbox[3]) / 2
                    title_center_y = (next_bbox[1] + next_bbox[3]) / 2

                    if (
                        next_key[0] == key[0]
                        and next_bold
                        and next_line
                        and next_bbox[0] > bbox[2]
                        and abs(marker_center_y - title_center_y) <= 2.0
                    ):
                        candidate = f"{line.strip()} {next_line.strip()}"
                        consume_next = True

            elif numbered_line.fullmatch(line):
                candidate = line.strip()

            elif line.rstrip(":").strip().casefold() in _STANDALONE_HEADINGS:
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

    def _chunk_table(
        self,
        table,
        document_name: str,
        table_index: int,
        initial_section_title: str | None,
        starting_chunk_index: int,
    ) -> list[TextChunk]:
        """Serialize table rows and repeat detected headers in every chunk."""

        table_id = (
            f"{document_name}:page-{table.page_number}:table-{table_index}"
        )

        def serialize_row(row) -> str:
            columns = [""] * table.column_count
            next_available = 0

            for cell in row.cells:
                column_index = cell.column_index

                if column_index is None:
                    while (
                        next_available < table.column_count
                        and columns[next_available]
                    ):
                        next_available += 1

                    if next_available >= table.column_count:
                        raise ValueError(
                            "More table cells than available columns"
                        )

                    column_index = next_available
                    next_available += 1

                if columns[column_index]:
                    columns[column_index] += " / " + cell.text.strip()
                else:
                    columns[column_index] = cell.text.strip()

            return " | ".join(columns)

        # Headers are context, not data rows. They are repeated in every
        # chunk but never included in the source data-row index range.
        header_text = "\\n".join(
            serialize_row(row) for row in table.header_rows
        )

        serialized_rows = []

        for row_index, row in enumerate(table.rows):
            columns_text = serialize_row(row)
            label = dict(table.section_labels).get(row_index)

            if label:
                columns = columns_text.split(" | ", 1)
                columns[0] = f"[{label}] {columns[0]}".strip()
                columns_text = " | ".join(columns)

            serialized_rows.append(columns_text)

        groups = []
        current_rows = []
        current_start = 0

        for row_index, row_text in enumerate(serialized_rows):
            candidate = current_rows + [row_text]
            candidate_data = "\\n".join(candidate)
            candidate_text = (
                f"{header_text}\\n{candidate_data}"
                if header_text
                else candidate_data
            )

            if current_rows and len(candidate_text) > self.chunk_size:
                groups.append(
                    (current_start, row_index, "\\n".join(current_rows))
                )
                current_rows = [row_text]
                current_start = row_index
            else:
                current_rows = candidate

        if current_rows:
            groups.append(
                (
                    current_start,
                    len(serialized_rows),
                    "\\n".join(current_rows),
                )
            )

        chunks = []

        for group_index, (row_start, row_end, data_text) in enumerate(groups):
            chunk_index = starting_chunk_index + group_index
            chunk_text = (
                f"{header_text}\\n{data_text}"
                if header_text
                else data_text
            )

            chunks.append(
                TextChunk(
                    chunk_id=(
                        f"{document_name}:page-{table.page_number}:"
                        f"chunk-{chunk_index}"
                    ),
                    document_name=document_name,
                    page_number=table.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    start_char=0,
                    end_char=len(chunk_text),
                    section_title=initial_section_title,
                    content_type="table",
                    table_id=table_id,
                    table_row_start=row_start,
                    table_row_end=row_end,
                    table_column_count=table.column_count,
                )
            )

        return chunks

    def chunk_document(
        self,
        document: IngestedDocument,
    ) -> list[TextChunk]:
        """Chunk page text and reconstructed tables with traceable metadata."""

        chunks: list[TextChunk] = []
        current_section_title: str | None = None

        for page in document.pages:
            page_chunks: list[TextChunk] = []

            if page.text.strip():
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

            for table_index, table in enumerate(page.tables):
                table_chunks = self._chunk_table(
                    table=table,
                    document_name=document.file_name,
                    table_index=table_index,
                    initial_section_title=current_section_title,
                    starting_chunk_index=len(page_chunks),
                )

                chunks.extend(table_chunks)
                page_chunks.extend(table_chunks)

        return chunks

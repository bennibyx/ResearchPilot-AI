from pathlib import Path

import pymupdf

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
    PDFTextBlock,
    PDFTextSpan,
)

from researchpilot.ingestion.pdf_table_detector import PDFTableDetector


DEFAULT_MAX_PDF_SIZE_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 500


def extract_pdf(
    pdf_path: str | Path,
    max_file_size_bytes: int = DEFAULT_MAX_PDF_SIZE_BYTES,
    max_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> IngestedDocument:

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    if type(max_file_size_bytes) is not int:
        raise TypeError("Maximum file size must be an integer")

    if type(max_pages) is not int:
        raise TypeError("Maximum page count must be an integer")

    if max_pages <= 0:
        raise ValueError("Maximum page count must be greater than zero")

    if max_file_size_bytes <= 0:
        raise ValueError("Maximum file size must be greater than zero")

    if path.stat().st_size > max_file_size_bytes:
        raise ValueError(
            f"PDF exceeds maximum allowed size of "
            f"{max_file_size_bytes} bytes"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError("Input file must have a .pdf extension")

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise ValueError(
            f"Unable to open PDF: {path.name}"
        ) from exc

    with document:

        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported")

        if document.page_count > max_pages:
            raise ValueError(
                f"PDF exceeds maximum allowed page count of {max_pages}"
            )

        pages = []
        table_detector = PDFTableDetector()

        for page_number, page in enumerate(document, start=1):

            # Preserve the original flattened text for compatibility.
            text = page.get_text("text").strip()

            # Extract spatially structured text blocks.
            text_blocks = []

            for block in page.get_text("blocks"):

                x0, y0, x1, y1 = block[:4]
                block_text = block[4]
                block_index = block[5]
                block_type = block[6]

                # PyMuPDF block type 0 represents text.
                # Image blocks are not stored as text.
                if block_type != 0 or not block_text.strip():
                    continue

                text_blocks.append(
                    PDFTextBlock(
                        block_index=block_index,
                        text=block_text.strip(),
                        bbox=(x0, y0, x1, y1),
                    )
                )

            text_spans = []
            page_dict = page.get_text("dict")

            for block_index, block in enumerate(page_dict["blocks"]):
                if block.get("type") != 0:
                    continue

                for line_index, line in enumerate(block.get("lines", [])):
                    for span in line.get("spans", []):
                        span_text = span["text"]

                        if not span_text.strip():
                            continue

                        text_spans.append(
                            PDFTextSpan(
                                text=span_text,
                                font=span["font"],
                                font_size=span["size"],
                                font_flags=span["flags"],
                                bbox=tuple(span["bbox"]),
                                block_index=block_index,
                                line_index=line_index,
                            )
                        )

            page_data = {
                "page_number": page_number,
                "text": text,
                "character_count": len(text),
                "has_text": bool(text),
                "image_count": len(page.get_images(full=True)),
                "text_blocks": text_blocks,
                "text_spans": text_spans,
            }

            detection_page = PageContent(**page_data)
            tables = table_detector.detect_structures(detection_page)

            pages.append(
                PageContent(
                    **page_data,
                    tables=tables,
                )
            )

        extracted_count = sum(page.has_text for page in pages)
        total_pages = len(pages)

        if extracted_count == 0:
            status = "no_extractable_text"
        elif extracted_count < total_pages:
            status = "partially_extracted"
        else:
            status = "extracted"

        pdf_metadata = document.metadata or {}

        metadata = DocumentMetadata(
            title=pdf_metadata.get("title") or None,
            author=pdf_metadata.get("author") or None,
            subject=pdf_metadata.get("subject") or None,
            creator=pdf_metadata.get("creator") or None,
        )

        return IngestedDocument(
            file_name=path.name,
            source_path=str(path.resolve()),
            page_count=total_pages,
            extracted_page_count=extracted_count,
            extraction_status=status,
            metadata=metadata,
            pages=pages,
        )

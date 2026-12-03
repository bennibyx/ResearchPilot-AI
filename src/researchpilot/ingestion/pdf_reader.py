from pathlib import Path

import pymupdf

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
)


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

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            pages.append(
                PageContent(
                    page_number=page_number,
                    text=text,
                    character_count=len(text),
                    has_text=bool(text),
                    image_count=len(page.get_images(full=True)),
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

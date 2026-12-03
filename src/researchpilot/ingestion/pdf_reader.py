from pathlib import Path

import pymupdf

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
)


def extract_pdf(pdf_path: str | Path) -> IngestedDocument:
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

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

        pages = []

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            pages.append(
                PageContent(
                    page_number=page_number,
                    text=text,
                    character_count=len(text),
                    has_text=bool(text),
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

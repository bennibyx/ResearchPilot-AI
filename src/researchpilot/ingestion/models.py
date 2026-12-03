from typing import Literal

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    page_number: int = Field(ge=1)
    text: str
    character_count: int = Field(ge=0)
    has_text: bool


class DocumentMetadata(BaseModel):
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    creator: str | None = None


class IngestedDocument(BaseModel):
    file_name: str
    source_path: str
    page_count: int
    extracted_page_count: int
    extraction_status: Literal[
        "extracted",
        "partially_extracted",
        "no_extractable_text",
    ]
    metadata: DocumentMetadata
    pages: list[PageContent]

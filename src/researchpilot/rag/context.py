"""Evidence context assembly for retrieval-augmented generation."""

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.retrieval.vector_store import RetrievedChunk


class EvidenceItem(BaseModel):
    """A retrieved passage with traceable source information."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str
    document_id: str
    chunk_id: str
    document_name: str
    page_number: int = Field(ge=1)
    section_title: str | None = None
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class AssembledContext(BaseModel):
    """Evidence selected and formatted for an LLM."""

    model_config = ConfigDict(frozen=True)

    question: str
    evidence: list[EvidenceItem]
    context_text: str
    excluded_chunk_ids: list[str]
    context_char_count: int = Field(ge=0)


class ContextAssembler:
    """Build a bounded, source-preserving context from retrieved chunks."""

    def __init__(self, max_context_chars: int = 12000) -> None:
        if type(max_context_chars) is not int or max_context_chars <= 0:
            raise ValueError("max_context_chars must be a positive integer")

        self.max_context_chars = max_context_chars

    @staticmethod
    def _format_evidence(item: EvidenceItem) -> str:
        """Format one passage without losing its source identity."""

        lines = [
            f"[{item.evidence_id}]",
            f"Document: {item.document_name}",
            f"Document ID: {item.document_id}",
            f"Chunk ID: {item.chunk_id}",
            f"Page: {item.page_number}",
        ]

        if item.section_title:
            lines.append(f"Section: {item.section_title}")

        lines.extend([
            "Evidence:",
            item.text,
        ])

        return "\n".join(lines)

    def assemble(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> AssembledContext:
        """Select whole evidence passages within the character budget."""

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not isinstance(chunks, list):
            raise TypeError("Chunks must be a list")

        seen_chunk_ids = set()
        for chunk in chunks:
            if not isinstance(chunk, RetrievedChunk):
                raise TypeError("Every chunk must be a RetrievedChunk")

            chunk_identity = (chunk.document_id, chunk.chunk_id)
            if chunk_identity in seen_chunk_ids:
                raise ValueError(
                    "Duplicate chunk identity: "
                    f"{chunk.document_id}/{chunk.chunk_id}"
                )
            seen_chunk_ids.add(chunk_identity)

        included = []
        excluded_chunk_ids = []
        formatted_passages = []

        for chunk in chunks:
            evidence_id = f"E{len(included) + 1}"

            item = EvidenceItem(
                evidence_id=evidence_id,
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                text=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )

            formatted = self._format_evidence(item)

            candidate = "\n\n".join(
                [*formatted_passages, formatted]
            )

            if len(candidate) > self.max_context_chars:
                excluded_chunk_ids.append(chunk.chunk_id)
                continue

            included.append(item)
            formatted_passages.append(formatted)

        context_text = "\n\n".join(formatted_passages)

        return AssembledContext(
            question=question.strip(),
            evidence=included,
            context_text=context_text,
            excluded_chunk_ids=excluded_chunk_ids,
            context_char_count=len(context_text),
        )

"""Evidence context assembly for retrieval-augmented generation."""

from collections import OrderedDict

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

    def __init__(
        self,
        max_context_chars: int = 12000,
        balance_documents: bool = False,
    ) -> None:
        if type(max_context_chars) is not int or max_context_chars <= 0:
            raise ValueError("max_context_chars must be a positive integer")
        if type(balance_documents) is not bool:
            raise ValueError("balance_documents must be a boolean")

        self.max_context_chars = max_context_chars
        self.balance_documents = balance_documents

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

        lines.extend(["Evidence:", item.text])
        return "\n".join(lines)

    def _select_balanced(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], list[str]]:
        """Select passages round-robin across documents within the budget."""

        groups = OrderedDict()
        for index, chunk in enumerate(chunks):
            groups.setdefault(chunk.document_id, []).append((index, chunk))

        queues = list(groups.values())
        selected = []
        selected_formatted = []
        excluded_indices = set()

        while any(queues):
            for queue in queues:
                if not queue:
                    continue

                index, chunk = queue.pop(0)

                temporary_item = EvidenceItem(
                    evidence_id=f"E{len(selected) + 1}",
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                )

                formatted = self._format_evidence(temporary_item)
                candidate = "\n\n".join(
                    [*selected_formatted, formatted]
                )

                if len(candidate) <= self.max_context_chars:
                    selected.append((index, chunk))
                    selected_formatted.append(formatted)
                else:
                    excluded_indices.add(index)

        excluded = [
            chunk.chunk_id
            for index, chunk in enumerate(chunks)
            if index in excluded_indices
        ]

        return [chunk for _, chunk in selected], excluded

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

        if self.balance_documents:
            selected_chunks, excluded_chunk_ids = (
                self._select_balanced(chunks)
            )
        else:
            selected_chunks = chunks
            excluded_chunk_ids = []

        included = []
        formatted_passages = []

        for chunk in selected_chunks:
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

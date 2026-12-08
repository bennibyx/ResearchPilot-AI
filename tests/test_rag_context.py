import pytest

from researchpilot.rag.context import ContextAssembler
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_chunk(
    chunk_id="chunk-1",
    document_id="doc-1",
    document_name="attention-paper.pdf",
    text="Self attention allows tokens to exchange information.",
    page_number=3,
    section_title="Multi-Head Attention",
):
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        embedding_model="fake-test-model",
        title="Attention Is All You Need",
        author="Test Author",
        section_title=section_title,
    )


def test_assembler_preserves_evidence_and_source_metadata():
    chunk = make_chunk()

    result = ContextAssembler().assemble(
        "How does attention work?",
        [chunk],
    )

    assert result.question == "How does attention work?"
    assert len(result.evidence) == 1

    evidence = result.evidence[0]
    assert evidence.evidence_id == "E1"
    assert evidence.document_id == chunk.document_id
    assert evidence.chunk_id == chunk.chunk_id
    assert evidence.document_name == chunk.document_name
    assert evidence.page_number == 3
    assert evidence.section_title == "Multi-Head Attention"
    assert evidence.text == chunk.text

    assert "[E1]" in result.context_text
    assert "Page: 3" in result.context_text
    assert "Section: Multi-Head Attention" in result.context_text
    assert result.context_char_count == len(result.context_text)


def test_assembler_assigns_sequential_evidence_labels():
    chunks = [
        make_chunk(chunk_id="chunk-1"),
        make_chunk(chunk_id="chunk-2", page_number=4),
    ]

    result = ContextAssembler().assemble("Explain attention", chunks)

    assert [item.evidence_id for item in result.evidence] == ["E1", "E2"]
    assert "[E1]" in result.context_text
    assert "[E2]" in result.context_text


def test_assembler_excludes_passages_that_exceed_budget():
    first = make_chunk(
        chunk_id="large",
        text="A" * 500,
    )
    second = make_chunk(
        chunk_id="small",
        text="Short evidence.",
    )

    single_result = ContextAssembler().assemble(
        "Explain attention",
        [second],
    )
    budget = single_result.context_char_count

    result = ContextAssembler(max_context_chars=budget).assemble(
        "Explain attention",
        [first, second],
    )

    assert [item.chunk_id for item in result.evidence] == ["small"]
    assert result.excluded_chunk_ids == ["large"]
    assert result.evidence[0].evidence_id == "E1"
    assert result.context_char_count <= budget
    assert "A" * 500 not in result.context_text


def test_assembler_rejects_duplicate_chunk_identity():
    chunks = [
        make_chunk(chunk_id="same"),
        make_chunk(chunk_id="same"),
    ]

    with pytest.raises(ValueError, match="Duplicate chunk identity"):
        ContextAssembler().assemble("Explain attention", chunks)


def test_assembler_allows_same_chunk_id_in_different_documents():
    chunks = [
        make_chunk(chunk_id="same", document_id="doc-1"),
        make_chunk(
            chunk_id="same",
            document_id="doc-2",
            document_name="another-paper.pdf",
        ),
    ]

    result = ContextAssembler().assemble("Compare evidence", chunks)

    assert len(result.evidence) == 2
    assert [item.document_id for item in result.evidence] == [
        "doc-1",
        "doc-2",
    ]


def test_assembler_returns_empty_context_for_no_chunks():
    result = ContextAssembler().assemble("Explain attention", [])

    assert result.evidence == []
    assert result.context_text == ""
    assert result.excluded_chunk_ids == []
    assert result.context_char_count == 0


@pytest.mark.parametrize("invalid_limit", [0, -1, 1.5, True, "100"])
def test_assembler_rejects_invalid_context_budget(invalid_limit):
    with pytest.raises(ValueError, match="positive integer"):
        ContextAssembler(max_context_chars=invalid_limit)


def test_assembler_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        ContextAssembler().assemble("   ", [])


def test_assembler_rejects_non_string_question():
    with pytest.raises(TypeError, match="Question must be a string"):
        ContextAssembler().assemble(None, [])


def test_assembler_rejects_non_list_chunks():
    with pytest.raises(TypeError, match="Chunks must be a list"):
        ContextAssembler().assemble("Explain attention", ())


def test_assembler_rejects_invalid_chunk_type():
    with pytest.raises(TypeError, match="Every chunk must be a RetrievedChunk"):
        ContextAssembler().assemble("Explain attention", ["not a chunk"])


def test_balanced_assembler_represents_both_documents():
    chunks = [
        make_chunk(chunk_id="a1", document_id="doc-a"),
        make_chunk(
            chunk_id="b1",
            document_id="doc-b",
            document_name="longformer.pdf",
        ),
        make_chunk(chunk_id="a2", document_id="doc-a"),
        make_chunk(
            chunk_id="b2",
            document_id="doc-b",
            document_name="longformer.pdf",
        ),
    ]

    result = ContextAssembler(balance_documents=True).assemble(
        "Compare papers",
        chunks,
    )

    represented = {item.document_id for item in result.evidence}

    assert represented == {"doc-a", "doc-b"}
    assert len(result.evidence) == 4
    assert [item.evidence_id for item in result.evidence] == [
        "E1", "E2", "E3", "E4"
    ]


def test_balanced_assembler_skips_large_passage_and_includes_other_paper():
    chunks = [
        make_chunk(
            chunk_id="large-a",
            document_id="doc-a",
            text="A" * 1000,
        ),
        make_chunk(
            chunk_id="small-a",
            document_id="doc-a",
            text="Small A evidence.",
        ),
        make_chunk(
            chunk_id="small-b",
            document_id="doc-b",
            document_name="longformer.pdf",
            text="Small B evidence.",
        ),
    ]

    small_b_context = ContextAssembler().assemble(
        "Compare papers",
        [chunks[2]],
    )
    budget = small_b_context.context_char_count

    result = ContextAssembler(
        max_context_chars=budget,
        balance_documents=True,
    ).assemble("Compare papers", chunks)

    included_ids = {item.chunk_id for item in result.evidence}

    assert "large-a" not in included_ids
    assert "small-b" in included_ids
    assert result.context_char_count <= budget
    assert "large-a" in result.excluded_chunk_ids


def test_unbalanced_assembler_preserves_original_selection_order():
    chunks = [
        make_chunk(chunk_id="a1", document_id="doc-a"),
        make_chunk(
            chunk_id="b1",
            document_id="doc-b",
            document_name="longformer.pdf",
        ),
    ]

    result = ContextAssembler().assemble("Compare papers", chunks)

    assert [item.chunk_id for item in result.evidence] == ["a1", "b1"]


def test_assembler_rejects_non_boolean_balance_option():
    with pytest.raises(ValueError, match="balance_documents"):
        ContextAssembler(balance_documents=1)

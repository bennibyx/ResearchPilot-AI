"""Conservative extraction of numerical values from detected PDF tables."""

import re
from decimal import Decimal, InvalidOperation

from researchpilot.evaluation.numerical.models import NumericalEvidenceValue
from researchpilot.ingestion.pdf_reader import IngestedDocument
from researchpilot.retrieval.chunking import DocumentChunker


METRIC_LABELS = {
    "ans.": "Answer F1",
    "supp.": "Supporting fact F1",
    "joint": "Joint F1",
}


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def _page_lines(page):
    grouped = {}

    for span in page.text_spans:
        key = (span.block_index, span.line_index)
        grouped.setdefault(key, []).append(span)

    lines = []

    for (block_index, line_index), spans in grouped.items():
        spans.sort(key=lambda span: span.bbox[0])
        text = " ".join(span.text.strip() for span in spans if span.text.strip())
        if text:
            lines.append({
                "block": block_index,
                "line": line_index,
                "text": text,
                "bbox": (
                    min(span.bbox[0] for span in spans),
                    min(span.bbox[1] for span in spans),
                    max(span.bbox[2] for span in spans),
                    max(span.bbox[3] for span in spans),
                ),
            })

    return sorted(lines, key=lambda item: (item["bbox"][1], item["bbox"][0]))


def _extract_table_context(page, table):
    lines = _page_lines(page)
    candidates = []

    for line in lines:
        x0, y0, x1, _ = line["bbox"]

        if (
            table.bbox[3] <= y0 <= table.bbox[3] + 30
            and x0 <= table.bbox[2]
            and x1 >= table.bbox[0]
            and re.match(r"Table\s+\d+\s*:", line["text"], re.IGNORECASE)
        ):
            caption_matches = re.findall(
                r"Table\s+\d+\s*:",
                line["text"],
                re.IGNORECASE,
            )
            candidates.extend([line] * len(caption_matches))

    if len(candidates) != 1:
        raise ValueError(
            f"Expected one nearby table caption; found {len(candidates)}"
        )

    caption = candidates[0]
    caption_text = caption["text"]
    block = caption["block"]
    caption_y = caption["bbox"][1]

    footnote_lines = [
        line["text"]
        for line in lines
        if line["block"] == block
        and line["line"] > caption["line"]
        and caption_y < line["bbox"][1] <= caption_y + 55
    ]
    footnote_text = " ".join(footnote_lines)

    dataset_match = re.search(r"\bHotpotQA\b", caption_text, re.IGNORECASE)

    if not dataset_match:
        raise ValueError("Caption does not identify a supported dataset")

    if not re.search(r"\bdistractor\s+setting\b", caption_text, re.IGNORECASE):
        raise ValueError("Caption does not identify the evaluation setting")

    if not re.search(r"\btest\s+set\b", caption_text, re.IGNORECASE):
        raise ValueError("Caption does not identify the evaluation split")

    if not re.search(r"\bF1\s+scores?\b", footnote_text, re.IGNORECASE):
        raise ValueError("Footnote does not establish the score unit")

    return (
        "HotpotQA",
        "test set (distractor setting)",
        "F1",
        caption_text,
        footnote_text,
    )


def extract_numerical_table_values(
    document: IngestedDocument,
    document_id: str,
    page_number: int,
    table_index: int,
    target_model: str,
) -> list[NumericalEvidenceValue]:
    """Extract auditable numerical cells for one model from a detected table."""

    if not document_id.strip() or not target_model.strip():
        raise ValueError("Document ID and target model cannot be blank")

    page = next(
        (item for item in document.pages if item.page_number == page_number),
        None,
    )

    if page is None:
        raise ValueError(f"Page {page_number} was not found")

    if not 0 <= table_index < len(page.tables):
        raise ValueError(f"Table index {table_index} was not found")

    table = page.tables[table_index]

    if table.confidence < 0.80:
        raise ValueError("Table detection confidence is too low")

    if table.column_count != 4 or not table.rows:
        raise ValueError("Unexpected table structure")

    header = table.rows[0].cells

    if (
        len(header) != 4
        or [cell.column_index for cell in header] != [0, 1, 2, 3]
        or [cell.text.strip().casefold() for cell in header]
        != ["model", "ans.", "supp.", "joint"]
    ):
        raise ValueError("Table headers do not match the expected structure")

    matching_rows = []

    for row_index, row in enumerate(table.rows[1:], start=1):
        model_cells = [
            cell for cell in row.cells
            if cell.column_index == 0
        ]

        if len(model_cells) == 1 and _normalise(model_cells[0].text) == _normalise(target_model):
            matching_rows.append((row_index, row))

    if len(matching_rows) != 1:
        raise ValueError(
            f"Expected one row for {target_model}; found {len(matching_rows)}"
        )

    row_index, row = matching_rows[0]

    if (
        len(row.cells) != 4
        or [cell.column_index for cell in row.cells] != [0, 1, 2, 3]
    ):
        raise ValueError("Target row contains missing or unassigned cells")

    dataset, evaluation_split, unit, caption_text, footnote_text = (
        _extract_table_context(page, table)
    )

    table_id = (
        f"{document.file_name}:page-{page_number}:table-{table_index}"
    )

    chunks = DocumentChunker().chunk_document(document)

    matching_chunks = [
        chunk for chunk in chunks
        if chunk.content_type == "table"
        and chunk.table_id == table_id
        and chunk.table_row_start is not None
        and chunk.table_row_end is not None
        and chunk.table_row_start <= row_index < chunk.table_row_end
    ]

    if len(matching_chunks) != 1:
        raise ValueError(
            f"Expected one retrieval chunk for table row {row_index}; "
            f"found {len(matching_chunks)}"
        )

    chunk = matching_chunks[0]
    model_name = row.cells[0].text.strip()
    results = []

    for column_index in range(1, 4):
        cell = row.cells[column_index]
        source_text = cell.text.strip()

        try:
            value = Decimal(source_text.replace(",", ""))
        except InvalidOperation as exc:
            raise ValueError(
                f"Invalid numerical cell: {source_text!r}"
            ) from exc

        if not value.is_finite():
            raise ValueError("Numerical cell must contain a finite value")

        metric_label = header[column_index].text.strip()

        results.append(
            NumericalEvidenceValue(
                document_id=document_id,
                evidence_id=(
                    f"{document_id}:page-{page_number}:"
                    f"table-{table_index}:row-{row_index}:col-{column_index}"
                ),
                chunk_id=chunk.chunk_id,
                page_number=page_number,
                dataset=dataset,
                model=model_name,
                metric=METRIC_LABELS[metric_label.casefold()],
                evaluation_split=evaluation_split,
                value=value,
                unit=unit,
                table_id=table_id,
                table_bbox=table.bbox,
                cell_bbox=cell.bbox,
                row_index=row_index,
                column_index=column_index,
                table_confidence=table.confidence,
                source_text=source_text,
                source_metric_label=metric_label,
                caption_text=caption_text,
            )
        )

    return results



def extract_numerical_values_from_result(
    result,
    page_number: int,
    table_index: int,
    target_model: str,
) -> list[NumericalEvidenceValue]:
    """Extract numerical evidence using the vector store's canonical ID."""
    from researchpilot.retrieval.pipeline import DocumentProcessingResult
    from researchpilot.retrieval.vector_store import ChromaVectorStore

    if not isinstance(result, DocumentProcessingResult):
        raise TypeError("result must be a DocumentProcessingResult")

    document_id = ChromaVectorStore.create_document_id(result)

    return extract_numerical_table_values(
        document=result.document,
        document_id=document_id,
        page_number=page_number,
        table_index=table_index,
        target_model=target_model,
    )

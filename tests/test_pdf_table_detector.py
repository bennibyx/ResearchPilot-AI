from pathlib import Path

import pytest

from researchpilot.ingestion.models import PageContent, PDFTextSpan
from researchpilot.ingestion.pdf_reader import extract_pdf
from researchpilot.ingestion.pdf_table_detector import PDFTableDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LONGFORMER_PDF = PROJECT_ROOT / "data/sample_papers/longformer.pdf"
TRANSFORMER_PDF = PROJECT_ROOT / "data/sample_papers/attention_is_all_you_need.pdf"


def make_span(text, x, y, block=0, line=0, width=25):
    return PDFTextSpan(
        text=text,
        font="Times-Roman",
        font_size=10.0,
        font_flags=0,
        bbox=(float(x), float(y), float(x + width), float(y + 10)),
        block_index=block,
        line_index=line,
    )


def make_page(spans, page_number=1):
    text = " ".join(span.text for span in spans)
    return PageContent(
        page_number=page_number,
        text=text,
        character_count=len(text),
        has_text=True,
        text_spans=spans,
    )


@pytest.fixture(scope="module")
def longformer_page_10():
    document = extract_pdf(LONGFORMER_PDF)
    return document.pages[9]


def test_detects_longformer_table_11_without_neighboring_content(
    longformer_page_10,
):
    candidates = PDFTableDetector().detect(longformer_page_10)

    assert len(candidates) == 1
    table = candidates[0]

    assert table.page_number == 10
    assert table.row_count == 7
    assert table.column_count == 4

    x0, y0, x1, y1 = table.bbox
    assert 70 <= x0 <= 75
    assert 285 <= x1 <= 295
    assert 64 <= y0 <= 70
    assert 145 <= y1 <= 155

    assert 0 in table.block_indices
    assert 1 in table.block_indices
    assert 2 not in table.block_indices
    assert 21 not in table.block_indices


@pytest.mark.parametrize(
    (
        "pdf_path",
        "page_index",
        "expected_rows",
        "expected_columns",
        "expected_blocks",
    ),
    [
        (TRANSFORMER_PDF, 8, 4, 5, (4,)),
        (TRANSFORMER_PDF, 8, 7, 3, (7,)),
        (LONGFORMER_PDF, 1, 9, 5, (7,)),
        (LONGFORMER_PDF, 8, 4, 4, (1,)),
        (LONGFORMER_PDF, 15, 5, 3, (3,)),
    ],
)
def test_detects_additional_scientific_tables(
    pdf_path,
    page_index,
    expected_rows,
    expected_columns,
    expected_blocks,
):
    document = extract_pdf(pdf_path)
    page = document.pages[page_index]

    candidates = PDFTableDetector().detect(page)

    matching = [
        candidate
        for candidate in candidates
        if (
            candidate.row_count == expected_rows
            and candidate.column_count == expected_columns
            and candidate.block_indices == expected_blocks
        )
    ]

    assert matching, (
        f"Expected table ({expected_rows} rows, "
        f"{expected_columns} columns, blocks {expected_blocks}); "
        f"found {candidates}"
    )


def test_rejects_longformer_page_without_table():
    document = extract_pdf(LONGFORMER_PDF)
    page = document.pages[3]

    assert PDFTableDetector().detect(page) == []


def test_rejects_ordinary_multiline_prose():
    spans = [
        make_span(
            "This is an ordinary paragraph containing explanatory text",
            72,
            100 + index * 14,
            line=index,
            width=350,
        )
        for index in range(6)
    ]

    assert PDFTableDetector().detect(make_page(spans)) == []


def test_rejects_aligned_prose_spans():
    spans = []

    for row_index in range(5):
        y = 100 + row_index * 14

        spans.extend(
            [
                make_span("The model uses", 72, y, line=row_index, width=65),
                make_span("a sequence of", 160, y, line=row_index, width=65),
                make_span("attention layers", 250, y, line=row_index, width=75),
            ]
        )

    assert PDFTableDetector().detect(make_page(spans)) == []


def test_builds_visual_rows_from_cells_in_different_pdf_blocks():
    spans = [
        make_span("Model", 72, 100, block=0),
        make_span("512", 160, 100, block=1),
        make_span("25.8", 250, 100, block=2),
    ]

    rows = PDFTableDetector()._build_global_rows(spans)

    assert len(rows) == 1
    assert len(rows[0].cells) == 3


def test_reconstructs_table_rows_split_across_two_pdf_blocks():
    spans = []

    for row_index in range(4):
        block = 0 if row_index < 2 else 1
        y = 100 + row_index * 14

        spans.extend(
            [
                make_span(f"M{row_index}", 72, y, block, row_index),
                make_span(str(100 + row_index), 160, y, block, row_index),
                make_span(str(200 + row_index), 250, y, block, row_index),
            ]
        )

    candidates = PDFTableDetector().detect(make_page(spans))

    assert len(candidates) == 1
    assert candidates[0].row_count == 4
    assert candidates[0].column_count == 3
    assert candidates[0].block_indices == (0, 1)


def test_does_not_reconstruct_blocks_with_misaligned_columns():
    spans = []

    for row_index in range(4):
        block = 0 if row_index < 2 else 1
        y = 100 + row_index * 14
        offset = 0 if block == 0 else 20

        spans.extend(
            [
                make_span(f"M{row_index}", 72 + offset, y, block, row_index),
                make_span(str(100 + row_index), 160 + offset, y, block, row_index),
                make_span(str(200 + row_index), 250 + offset, y, block, row_index),
            ]
        )

    candidates = PDFTableDetector().detect(make_page(spans))

    assert candidates == []


def test_detects_sparse_table_with_reference_row_and_empty_columns():
    rows = [
        [(72, "Base"), (150, "6"), (230, "512"), (310, "2048"), (430, "25.8")],
        [(72, "A"), (310, "1024"), (430, "24.9")],
        [(72, "B"), (310, "512"), (430, "25.5")],
        [(72, "C"), (150, "8"), (430, "25.7")],
        [(72, "D"), (230, "1024"), (430, "26.0")],
    ]

    spans = []

    for row_index, cells in enumerate(rows):
        y = 100.0 + row_index * 14.0

        for x, value in cells:
            spans.append(
                make_span(value, x, y, line=row_index, width=35)
            )

    page = make_page(spans)
    detector = PDFTableDetector()
    visual_rows = detector._build_rows(spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=page.page_number,
    )

    assert result is not None

    candidate = result.candidate
    accepted_rows = result.rows

    assert candidate.row_count == 5
    assert candidate.column_count == 5
    assert len(accepted_rows) == 5


def test_sparse_detector_preserves_rows_above_reference_row():
    rows = [
        [(72, "A"), (310, "1024"), (430, "24.9")],
        [
            (72, "Base"),
            (150, "6"),
            (230, "512"),
            (310, "2048"),
            (430, "25.8"),
        ],
        [(72, "B"), (310, "512"), (430, "25.5")],
        [(72, "C"), (150, "8"), (430, "25.7")],
        [(72, "D"), (230, "1024"), (430, "26.0")],
    ]

    spans = []
    for row_index, cells in enumerate(rows):
        y = 100.0 + row_index * 14.0
        for x, value in cells:
            spans.append(
                make_span(value, x, y, line=row_index, width=35)
            )

    detector = PDFTableDetector()
    visual_rows = detector._build_rows(spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=1,
    )

    assert result is not None
    assert result.candidate.row_count == 5
    assert len(result.rows) == 5

    accepted_text = [
        " ".join(span.text for span in row.spans)
        for row in result.rows
    ]
    assert accepted_text[0].startswith("A")
    assert accepted_text[1].startswith("Base")


def test_detects_transformer_table_3_sparse_rows_without_footnote():
    document = extract_pdf(TRANSFORMER_PDF)
    page = document.pages[8]
    detector = PDFTableDetector()

    table_spans = [
        span
        for span in page.text_spans
        if 125 <= span.bbox[1] <= 400
    ]

    visual_rows = detector._build_global_rows(table_spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=page.page_number,
    )

    assert result is not None

    candidate = result.candidate
    accepted_rows = result.rows

    assert candidate.row_count == 20
    assert candidate.column_count == 13
    assert len(accepted_rows) == 20

    # Verify preservation of sparse logical column positions.
    assert len(result.column_anchors) == 13
    assert len(result.cell_column_indices) == 20

    first_sparse_row_index = min(
        range(len(accepted_rows)),
        key=lambda index: abs(
            accepted_rows[index].center_y - 173.1
        ),
    )
    assert result.cell_column_indices[first_sparse_row_index] == (
        4, 5, 6, 10, 11
    )

    section_c_index = min(
        range(len(accepted_rows)),
        key=lambda index: abs(
            accepted_rows[index].center_y - 274.8
        ),
    )
    assert result.cell_column_indices[section_c_index] == (
        None, 2, 5, 6, 10, 11, 12
    )
    assert (section_c_index, "(C)") in result.section_labels
    section_e_indices = [
        index
        for index, row in enumerate(accepted_rows)
        if any(
            "positional embedding instead of sinusoids" in span.text
            for span in row.spans
        )
    ]

    assert len(section_e_indices) == 1

    section_e_index = section_e_indices[0]

    assert result.cell_column_indices[section_e_index] == (
        None, None, 10, 11
    )
    assert (section_e_index, "(E)") in result.section_labels

    accepted_text = [
        " ".join(span.text for span in row.spans)
        for row in accepted_rows
    ]

    assert any("(C)" in row_text for row_text in accepted_text)
    assert any("(E)" in row_text for row_text in accepted_text)

    # Verify the final "big" configuration row and its sparse mapping.
    big_row_indices = [
        index
        for index, row in enumerate(accepted_rows)
        if row.cells
        and " ".join(span.text for span in row.cells[0].spans).strip() == "big"
    ]

    assert len(big_row_indices) == 1

    big_row_index = big_row_indices[0]

    assert result.cell_column_indices[big_row_index] == (
        0, 1, 2, 3, 4, 7, 9, 10, 11, 12
    )

    big_row_cells = [
        " ".join(span.text for span in cell.spans).strip()
        for cell in accepted_rows[big_row_index].cells
    ]

    assert big_row_cells == [
        "big", "6", "1024", "4096", "16",
        "0.3", "300K", "4.33", "26.4", "213",
    ]


def test_detects_sparse_transformer_table_3_without_footnote():
    document = extract_pdf(TRANSFORMER_PDF)
    page = document.pages[8]

    detector = PDFTableDetector()

    table_spans = [
        span
        for span in page.text_spans
        if 125 <= span.bbox[1] <= 400
    ]

    visual_rows = detector._build_global_rows(table_spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=page.page_number,
    )

    assert result is not None

    candidate = result.candidate
    accepted_rows = result.rows

    assert candidate.page_number == 9
    assert candidate.row_count == 20
    assert candidate.column_count == 13
    assert len(accepted_rows) == 20

    accepted_text = [
        " ".join(span.text for span in row.spans)
        for row in accepted_rows
    ]

    assert any("(C)" in row for row in accepted_text)
    assert any(
        "(E)" in row
        and "positional embedding instead of sinusoids" in row
        for row in accepted_text
    )


@pytest.mark.parametrize("page_index", [2, 3])
def test_sparse_detector_rejects_longformer_prose_pages(page_index):
    document = extract_pdf(LONGFORMER_PDF)
    page = document.pages[page_index]

    detector = PDFTableDetector()
    visual_rows = detector._build_global_rows(page.text_spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=page.page_number,
    )

    assert result is None


def test_sparse_detector_rejects_duplicate_reference_anchors():
    rows = [
        [
            (72, "Base"),
            (150, "100"),
            (152, "200"),
            (230, "300"),
        ],
        [
            (72, "A"),
            (150, "110"),
            (230, "310"),
        ],
        [
            (72, "B"),
            (150, "120"),
            (230, "320"),
        ],
        [
            (72, "C"),
            (150, "130"),
            (230, "330"),
        ],
    ]

    spans = []

    for row_index, cells in enumerate(rows):
        y = 100.0 + row_index * 14.0
        for x, value in cells:
            spans.append(
                make_span(value, x, y, line=row_index, width=1)
            )

    detector = PDFTableDetector(cell_x_gap=0.5)
    visual_rows = detector._build_rows(spans)

    result = detector._analyze_sparse_table(
        visual_rows,
        page_number=1,
    )

    assert result is None



def test_sparse_cell_mapping_rejects_equidistant_anchor_ambiguity():
    spans = [
        make_span("100", 100, 100, width=5),
        make_span("200", 120, 100, width=5),
        make_span("150", 110, 114, width=5),
    ]

    detector = PDFTableDetector(alignment_tolerance=10.0)
    visual_rows = detector._build_rows(spans)

    ambiguous_row = visual_rows[1]

    result = detector._map_sparse_row_cells(
        ambiguous_row,
        anchors=[100.0, 120.0],
        alignment_tolerance=10.0,
        max_cell_width=30.0,
    )

    assert result is None


def test_sparse_cell_mapping_uses_right_edge_for_numeric_cells():
    spans = [
        make_span("3 . 3 · 10", 407.34, 100, width=34.37),
    ]

    detector = PDFTableDetector(alignment_tolerance=4.0)
    row = detector._build_rows(spans)[0]

    result = detector._map_sparse_row_cells(
        row,
        anchors=[136.67, 294.94, 333.73, 383.24, 435.26],
        alignment_tolerance=4.0,
        max_cell_width=30.0,
    )

    assert result == (4,)


def test_sparse_cell_mapping_does_not_use_right_edge_for_text_cells():
    spans = [
        make_span("descriptive text", 407.34, 100, width=34.37),
    ]

    detector = PDFTableDetector(alignment_tolerance=4.0)
    row = detector._build_rows(spans)[0]

    result = detector._map_sparse_row_cells(
        row,
        anchors=[136.67, 294.94, 333.73, 383.24, 435.26],
        alignment_tolerance=4.0,
        max_cell_width=30.0,
    )

    assert result == (None,)

def test_detect_structures_preserves_transformer_sparse_table():
    document = extract_pdf(TRANSFORMER_PDF)
    page = document.pages[8]

    tables = PDFTableDetector().detect_structures(page)

    assert len(tables) == 1

    table = tables[0]
    assert table.page_number == 9
    assert table.row_count == 20
    assert table.column_count == 13
    assert len(table.rows) == 20
    assert len(table.column_anchors) == 13
    assert (10, "(C)") in table.section_labels
    assert (18, "(E)") in table.section_labels

    first_row = table.rows[0]
    assert first_row.cells[0].text == "base"
    assert first_row.cells[0].column_index == 0
    assert first_row.cells[-1].column_index == 12


def test_detect_structures_preserves_longformer_dense_table():
    document = extract_pdf(LONGFORMER_PDF)
    page = document.pages[9]

    tables = PDFTableDetector().detect_structures(page)

    assert len(tables) == 1

    table = tables[0]
    assert table.page_number == 10
    assert table.row_count == 7
    assert table.column_count == 4
    assert len(table.rows) == 7
    assert len(table.column_anchors) == 4

    first_row = table.rows[0]
    assert [cell.column_index for cell in first_row.cells] == [0, 1, 2, 3]
    assert first_row.cells[0].text == "Discourse-aware ( 2018 )"
    assert first_row.cells[1].text == "35.80"
    assert first_row.cells[3].text == "31.80"



def test_detect_structures_preserves_all_four_longformer_page_16_columns():
    document = extract_pdf(LONGFORMER_PDF)
    page = document.pages[15]

    tables = PDFTableDetector().detect_structures(page)

    assert len(tables) == 1

    table = tables[0]

    assert table.page_number == 16
    assert table.row_count == 5
    assert table.column_count == 4
    assert len(table.column_anchors) == 4
    assert len(table.rows) == 5

    expected_rows = [
        ["Epochs", "15", "5", "5"],
        ["LR", "3e-5", "3e-5", "5e-5"],
        ["Warmup steps", "200", "1000", "1000"],
        ["Batch size", "32", "32", "32"],
        ["Optimizer", "Adam", "Adam", "Adam"],
    ]

    for row, expected in zip(table.rows, expected_rows):
        assert [cell.text for cell in row.cells] == expected
        assert [cell.column_index for cell in row.cells] == [
            0, 1, 2, 3
        ]


def test_detect_structures_preserves_longformer_page_5_four_columns():
    document = extract_pdf(LONGFORMER_PDF)
    page = document.pages[4]

    tables = PDFTableDetector().detect_structures(page)

    assert len(tables) == 1

    table = tables[0]

    assert table.page_number == 5
    assert table.row_count == 12
    assert table.column_count == 4
    assert len(table.rows) == 12
    assert len(table.column_anchors) == 4
    assert table.block_indices == [8, 9, 10]

    section_labels = [
        " ".join(label.split())
        for _, label in table.section_labels
    ]
    assert section_labels == ["Dataset text8", "Dataset enwik8"]
    assert [index for index, _ in table.section_labels] == [0, 5]

    assert [
        " ".join(cell.text.split())
        for cell in table.rows[0].cells
    ] == ["Dataset text8"]

    assert [
        " ".join(cell.text.split())
        for cell in table.rows[5].cells
    ] == ["Dataset enwik8"]

    model_rows = [
        row
        for index, row in enumerate(table.rows)
        if index not in {0, 5}
    ]

    assert len(model_rows) == 10

    for row in model_rows:
        assert len(row.cells) == 4
        assert [cell.column_index for cell in row.cells] == [
            0, 1, 2, 3
        ]

    reformer_row = table.rows[8]
    assert reformer_row.cells[0].text.startswith("Reformer")
    assert reformer_row.cells[1].text == "-"
    assert reformer_row.cells[1].column_index == 1



def test_header_guided_mapping_preserves_columns_when_intermediate_cell_is_missing():
    spans = [
        make_span("Dataset A", 150, 80, block=10, width=25),
        make_span("Dataset B", 230, 80, block=10, width=25),
        make_span("Dataset C", 310, 80, block=10, width=25),
    ]

    rows = [
        [
            ("Model A", 72),
            ("Value A1", 150),
            ("Value A2", 230),
            ("Value A3", 310),
        ],
        [
            ("Model B", 72),
            ("Value B1", 150),
            ("Value B2", 230),
            ("Value B3", 310),
        ],
        [
            ("Model C", 72),
            ("Value C2", 230),
            ("Value C3", 310),
        ],
        [
            ("Model D", 72),
            ("Value D1", 150),
            ("Value D2", 230),
            ("Value D3", 310),
        ],
    ]

    for row_index, cells in enumerate(rows):
        y = 110 + row_index * 14

        for text, x in cells:
            spans.append(
                make_span(
                    text,
                    x,
                    y,
                    block=0,
                    line=row_index,
                    width=25,
                )
            )

    structures = PDFTableDetector().detect_structures(make_page(spans))

    matching = [
        structure
        for structure in structures
        if set(structure.block_indices) == {0, 10}
    ]

    assert len(matching) == 1

    table = matching[0]

    assert table.column_count == 4
    assert table.row_count == 4

    actual_mapping = tuple(
        cell.column_index for cell in table.rows[2].cells
    )

    assert actual_mapping == (0, 2, 3)

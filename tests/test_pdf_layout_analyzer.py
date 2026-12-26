import pymupdf
import pytest


def create_vector_figure_pdf(path):
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)

    # Draw a simple vector-based diagram.
    page.draw_rect(
        pymupdf.Rect(100, 150, 220, 220),
        color=(0, 0, 0),
        fill=(0.8, 0.8, 0.8),
    )
    page.draw_rect(
        pymupdf.Rect(320, 150, 440, 220),
        color=(0, 0, 0),
        fill=(0.8, 0.8, 0.8),
    )
    page.draw_line(
        pymupdf.Point(220, 185),
        pymupdf.Point(320, 185),
        color=(0, 0, 0),
        width=2,
    )

    # Caption below the diagram.
    page.insert_text(
        pymupdf.Point(100, 260),
        "Figure 1: Overview of the model architecture",
    )

    document.save(path)
    document.close()


def test_synthetic_vector_figure_contains_drawings(tmp_path):
    pdf_path = tmp_path / "vector_figure.pdf"
    create_vector_figure_pdf(pdf_path)

    document = pymupdf.open(pdf_path)
    page = document[0]

    drawings = page.get_drawings()
    text_blocks = page.get_text("blocks")

    document.close()

    assert len(drawings) >= 3
    assert any("Figure 1:" in block[4] for block in text_blocks)


def test_synthetic_image_exposes_page_placement(tmp_path):
    pdf_path = tmp_path / "image_figure.pdf"
    image_path = tmp_path / "test_image.png"

    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB,
        pymupdf.IRect(0, 0, 20, 20),
        0,
    )
    pixmap.clear_with(255)
    pixmap.save(image_path)

    document = pymupdf.open()
    page = document.new_page(width=612, height=792)

    page.insert_image(
        pymupdf.Rect(100, 150, 300, 300),
        filename=str(image_path),
    )

    document.save(pdf_path)
    document.close()

    document = pymupdf.open(pdf_path)
    page = document[0]

    image_info = page.get_image_info(xrefs=True)

    document.close()

    assert len(image_info) >= 1

    bbox = image_info[0]["bbox"]

    assert bbox == pytest.approx((125, 150, 275, 300))


def test_synthetic_table_exposes_vector_rules(tmp_path):
    pdf_path = tmp_path / "table.pdf"

    document = pymupdf.open()
    page = document.new_page(width=612, height=792)

    x_positions = [100, 220, 340]
    y_positions = [150, 200, 250]

    for y in y_positions:
        page.draw_line(
            pymupdf.Point(x_positions[0], y),
            pymupdf.Point(x_positions[-1], y),
            color=(0, 0, 0),
            width=1,
        )

    for x in x_positions:
        page.draw_line(
            pymupdf.Point(x, y_positions[0]),
            pymupdf.Point(x, y_positions[-1]),
            color=(0, 0, 0),
            width=1,
        )

    page.insert_text(
        pymupdf.Point(100, 280),
        "Table 1: Experimental results",
    )

    document.save(pdf_path)
    document.close()

    document = pymupdf.open(pdf_path)
    page = document[0]

    drawings = page.get_drawings()
    text_blocks = page.get_text("blocks")

    document.close()

    assert len(drawings) >= 6
    assert any("Table 1:" in block[4] for block in text_blocks)


from researchpilot.ingestion.pdf_layout_analyzer import PDFLayoutAnalyzer


def test_analyzer_clusters_connected_vector_figure(tmp_path):
    pdf_path = tmp_path / "vector_figure.pdf"
    create_vector_figure_pdf(pdf_path)

    analyzer = PDFLayoutAnalyzer()

    document = pymupdf.open(pdf_path)
    try:
        regions = analyzer.analyze_page(document[0], page_number=1)
    finally:
        document.close()

    assert len(regions) == 1

    region = regions[0]
    assert region.region_type == "unknown"
    assert region.drawing_count == 3
    assert region.image_count == 0
    assert region.page_number == 1


def test_analyzer_detects_image_placement_region(tmp_path):
    pdf_path = tmp_path / "image_figure.pdf"
    image_path = tmp_path / "test_image.png"

    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB,
        pymupdf.IRect(0, 0, 20, 20),
        0,
    )
    pixmap.clear_with(255)
    pixmap.save(image_path)

    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(
        pymupdf.Rect(100, 150, 300, 300),
        filename=str(image_path),
    )
    document.save(pdf_path)
    document.close()

    analyzer = PDFLayoutAnalyzer()

    document = pymupdf.open(pdf_path)
    try:
        regions = analyzer.analyze_page(document[0], page_number=1)
    finally:
        document.close()

    assert len(regions) == 1
    assert regions[0].image_count == 1
    assert regions[0].drawing_count == 0
    assert regions[0].bbox == pytest.approx(
        (125, 150, 275, 300)
    )


def test_analyzer_clusters_table_rules(tmp_path):
    pdf_path = tmp_path / "table.pdf"
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)

    for y in [150, 200, 250]:
        page.draw_line(
            pymupdf.Point(100, y),
            pymupdf.Point(340, y),
            color=(0, 0, 0),
        )

    for x in [100, 220, 340]:
        page.draw_line(
            pymupdf.Point(x, 150),
            pymupdf.Point(x, 250),
            color=(0, 0, 0),
        )

    document.save(pdf_path)
    document.close()

    analyzer = PDFLayoutAnalyzer()

    document = pymupdf.open(pdf_path)
    try:
        regions = analyzer.analyze_page(document[0], page_number=1)
    finally:
        document.close()

    assert len(regions) == 1
    assert regions[0].drawing_count == 6


@pytest.mark.parametrize("invalid_gap", [-1, float("inf"), float("nan")])
def test_analyzer_rejects_invalid_cluster_gap(invalid_gap):
    with pytest.raises(ValueError, match="max_cluster_gap"):
        PDFLayoutAnalyzer(max_cluster_gap=invalid_gap)

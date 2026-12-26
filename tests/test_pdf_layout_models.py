import pytest
from pydantic import ValidationError

from researchpilot.ingestion.models import (
    PDFCaption,
    PDFVisualRegion,
)


def make_caption():
    return PDFCaption(
        text="Figure 1: Model architecture",
        bbox=(100.0, 200.0, 400.0, 220.0),
        block_index=3,
        caption_type="figure",
        caption_number=1,
    )


def make_region(**overrides):
    values = {
        "page_number": 2,
        "bbox": (90.0, 100.0, 420.0, 450.0),
        "region_type": "figure",
        "caption": make_caption(),
        "associated_block_indices": [3, 4, 5],
        "drawing_count": 120,
        "image_count": 0,
        "classification_reasons": [
            "Explicit figure caption",
            "Spatially associated vector drawings",
        ],
    }
    values.update(overrides)
    return PDFVisualRegion(**values)


def test_figure_caption_accepts_valid_data():
    caption = make_caption()

    assert caption.caption_type == "figure"
    assert caption.caption_number == 1
    assert caption.block_index == 3


def test_table_caption_accepts_valid_data():
    caption = PDFCaption(
        text="Table 2: Dataset statistics",
        bbox=(50.0, 100.0, 300.0, 120.0),
        block_index=4,
        caption_type="table",
        caption_number=2,
    )

    assert caption.caption_type == "table"


def test_caption_rejects_invalid_bbox():
    with pytest.raises(ValidationError):
        PDFCaption(
            text="Figure 1",
            bbox=(100.0, 200.0, 50.0, 220.0),
            block_index=0,
            caption_type="figure",
            caption_number=1,
        )


def test_caption_rejects_negative_block_index():
    with pytest.raises(ValidationError):
        PDFCaption(
            text="Figure 1",
            bbox=(0.0, 0.0, 100.0, 20.0),
            block_index=-1,
            caption_type="figure",
            caption_number=1,
        )


def test_region_accepts_valid_figure():
    region = make_region()

    assert region.page_number == 2
    assert region.region_type == "figure"
    assert region.drawing_count == 120
    assert region.caption.caption_number == 1


def test_region_accepts_table_without_caption():
    region = make_region(
        region_type="table",
        caption=None,
        drawing_count=33,
    )

    assert region.region_type == "table"
    assert region.caption is None


def test_region_accepts_unknown_without_caption():
    region = make_region(
        region_type="unknown",
        caption=None,
        classification_reasons=["Insufficient classification evidence"],
    )

    assert region.region_type == "unknown"


def test_region_rejects_invalid_page_number():
    with pytest.raises(ValidationError):
        make_region(page_number=0)


def test_region_rejects_invalid_bbox():
    with pytest.raises(ValidationError):
        make_region(bbox=(100.0, 100.0, 50.0, 200.0))


def test_region_rejects_negative_drawing_count():
    with pytest.raises(ValidationError):
        make_region(drawing_count=-1)


def test_region_rejects_negative_image_count():
    with pytest.raises(ValidationError):
        make_region(image_count=-1)


def test_region_rejects_negative_block_indices():
    with pytest.raises(ValidationError):
        make_region(associated_block_indices=[2, -1])


def test_region_rejects_empty_classification_reason():
    with pytest.raises(ValidationError):
        make_region(classification_reasons=[""])


@pytest.mark.parametrize(
    "bbox",
    [
        (float("nan"), 0.0, 100.0, 100.0),
        (0.0, float("inf"), 100.0, 100.0),
        (0.0, 0.0, float("-inf"), 100.0),
    ],
)
def test_caption_rejects_non_finite_coordinates(bbox):
    with pytest.raises(ValidationError):
        PDFCaption(
            text="Figure 1",
            bbox=bbox,
            block_index=0,
            caption_type="figure",
            caption_number=1,
        )


def test_region_rejects_duplicate_block_indices():
    with pytest.raises(ValidationError, match="unique"):
        make_region(associated_block_indices=[2, 2, 3])


def test_region_rejects_mismatched_caption_type():
    with pytest.raises(ValidationError, match="match"):
        make_region(
            region_type="table",
            caption=make_caption(),
        )


def test_region_rejects_empty_classification_reasons():
    with pytest.raises(ValidationError):
        make_region(classification_reasons=[])


def test_region_accepts_zero_drawing_and_image_counts():
    region = make_region(
        drawing_count=0,
        image_count=0,
        region_type="unknown",
        caption=None,
    )

    assert region.drawing_count == 0
    assert region.image_count == 0

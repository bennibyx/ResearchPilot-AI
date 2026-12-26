"""Spatial analysis of visual elements in PDF pages."""

from dataclasses import dataclass
from math import hypot, isfinite

from researchpilot.ingestion.models import PDFVisualRegion


@dataclass(frozen=True)
class _VisualElement:
    """A drawing or image placement detected on a PDF page."""

    bbox: tuple[float, float, float, float]
    element_type: str


def _normalize_bbox(raw_bbox) -> tuple[float, float, float, float] | None:
    """Convert a PyMuPDF rectangle into validated coordinates."""
    try:
        bbox = tuple(float(value) for value in raw_bbox)
    except (TypeError, ValueError):
        return None

    if len(bbox) != 4 or not all(isfinite(value) for value in bbox):
        return None

    x0, y0, x1, y1 = bbox

    if x1 < x0 or y1 < y0:
        return None

    return bbox


def _bbox_gap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Calculate the shortest distance between two rectangles."""
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second

    dx = max(ax0 - bx1, bx0 - ax1, 0.0)
    dy = max(ay0 - by1, by0 - ay1, 0.0)

    return hypot(dx, dy)


class PDFLayoutAnalyzer:
    """Extract and spatially cluster PDF visual elements."""

    def __init__(self, max_cluster_gap: float = 8.0) -> None:
        if not isfinite(max_cluster_gap) or max_cluster_gap < 0:
            raise ValueError("max_cluster_gap must be finite and non-negative")

        self.max_cluster_gap = max_cluster_gap

    def _extract_elements(self, page) -> list[_VisualElement]:
        """Extract vector drawing and image-placement geometry."""
        elements = []

        for drawing in page.get_drawings():
            bbox = _normalize_bbox(drawing.get("rect"))

            if bbox is not None:
                elements.append(
                    _VisualElement(
                        bbox=bbox,
                        element_type="drawing",
                    )
                )

        for image in page.get_image_info(xrefs=True):
            bbox = _normalize_bbox(image.get("bbox"))

            if bbox is not None:
                elements.append(
                    _VisualElement(
                        bbox=bbox,
                        element_type="image",
                    )
                )

        return elements

    def _cluster_elements(
        self,
        elements: list[_VisualElement],
    ) -> list[list[_VisualElement]]:
        """Group elements whose bounding boxes overlap or are nearby."""
        parent = list(range(len(elements)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> None:
            first_root = find(first)
            second_root = find(second)

            if first_root != second_root:
                parent[second_root] = first_root

        ordered = sorted(
            range(len(elements)),
            key=lambda index: elements[index].bbox[0],
        )

        for position, first_index in enumerate(ordered):
            first_bbox = elements[first_index].bbox
            first_right = first_bbox[2]

            for second_index in ordered[position + 1:]:
                second_bbox = elements[second_index].bbox

                if second_bbox[0] > first_right + self.max_cluster_gap:
                    break

                if (
                    _bbox_gap(first_bbox, second_bbox)
                    <= self.max_cluster_gap
                ):
                    union(first_index, second_index)

        clusters = {}

        for index, element in enumerate(elements):
            root = find(index)
            clusters.setdefault(root, []).append(element)

        return list(clusters.values())

    def analyze_page(self, page, page_number: int) -> list[PDFVisualRegion]:
        """Return spatially clustered candidate visual regions."""
        if type(page_number) is not int or page_number < 1:
            raise ValueError("page_number must be a positive integer")

        elements = self._extract_elements(page)
        clusters = self._cluster_elements(elements)

        regions = []

        for cluster in clusters:
            boxes = [element.bbox for element in cluster]

            bbox = (
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            )

            drawing_count = sum(
                element.element_type == "drawing"
                for element in cluster
            )
            image_count = sum(
                element.element_type == "image"
                for element in cluster
            )

            regions.append(
                PDFVisualRegion(
                    page_number=page_number,
                    bbox=bbox,
                    region_type="unknown",
                    associated_block_indices=[],
                    drawing_count=drawing_count,
                    image_count=image_count,
                    classification_reasons=[
                        "Spatially clustered vector drawings or image placements"
                    ],
                )
            )

        return sorted(
            regions,
            key=lambda region: (region.bbox[1], region.bbox[0]),
        )

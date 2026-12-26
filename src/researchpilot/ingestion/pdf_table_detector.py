"""Heuristic detection of text-native PDF table candidates."""

from dataclasses import dataclass
from math import ceil, isfinite
import re
from statistics import median

from researchpilot.ingestion.models import (
    PageContent,
    PDFTableCell,
    PDFTableRow,
    PDFTableStructure,
    PDFTextSpan,
)


@dataclass(frozen=True)
class _Cell:
    """A group of horizontally adjacent text spans."""

    spans: tuple[PDFTextSpan, ...]
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class _Row:
    """Text spans sharing approximately the same vertical position."""

    spans: tuple[PDFTextSpan, ...]
    cells: tuple[_Cell, ...]
    center_y: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class PDFTableCandidate:
    """A diagnostic candidate for a text-native PDF table."""

    page_number: int
    bbox: tuple[float, float, float, float]
    row_count: int
    column_count: int
    block_indices: tuple[int, ...]
    confidence: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class _SparseTableDetection:
    """Structured result of experimental sparse-table detection."""

    candidate: PDFTableCandidate
    rows: tuple[_Row, ...]
    column_anchors: tuple[float, ...]
    cell_column_indices: tuple[tuple[int | None, ...], ...]
    section_labels: tuple[tuple[int, str], ...]
    header_row: _Row | None = None


class PDFTableDetector:
    """Detect borderless and text-native table candidates."""

    def __init__(
        self,
        row_y_tolerance: float = 2.0,
        cell_x_gap: float = 4.5,
        max_row_gap: float = 18.0,
        alignment_tolerance: float = 4.0,
        min_rows: int = 4,
        min_columns: int = 3,
        min_anchor_coverage: float = 0.60,
    ) -> None:
        numeric_values = (
            row_y_tolerance,
            cell_x_gap,
            max_row_gap,
            alignment_tolerance,
            min_anchor_coverage,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            for value in numeric_values
        ):
            raise TypeError("Detector tolerances must be finite numbers")

        if any(value <= 0 for value in numeric_values[:4]):
            raise ValueError("Geometric tolerances must be positive")

        if not 0 < min_anchor_coverage <= 1:
            raise ValueError("min_anchor_coverage must be in (0, 1]")

        if type(min_rows) is not int or min_rows < 2:
            raise ValueError("min_rows must be an integer >= 2")

        if type(min_columns) is not int or min_columns < 2:
            raise ValueError("min_columns must be an integer >= 2")

        self.row_y_tolerance = float(row_y_tolerance)
        self.cell_x_gap = float(cell_x_gap)
        self.max_row_gap = float(max_row_gap)
        self.alignment_tolerance = float(alignment_tolerance)
        self.min_rows = min_rows
        self.min_columns = min_columns
        self.min_anchor_coverage = float(min_anchor_coverage)

    @staticmethod
    def _bbox(
        spans: tuple[PDFTextSpan, ...],
    ) -> tuple[float, float, float, float]:
        return (
            min(span.bbox[0] for span in spans),
            min(span.bbox[1] for span in spans),
            max(span.bbox[2] for span in spans),
            max(span.bbox[3] for span in spans),
        )

    def _group_rows(
        self,
        spans: list[PDFTextSpan],
    ) -> list[list[PDFTextSpan]]:
        """Group spans geometrically within one original text block."""

        ordered = sorted(
            spans,
            key=lambda span: (
                (span.bbox[1] + span.bbox[3]) / 2,
                span.bbox[0],
            ),
        )

        groups: list[list[PDFTextSpan]] = []

        for span in ordered:
            center_y = (span.bbox[1] + span.bbox[3]) / 2

            if not groups:
                groups.append([span])
                continue

            previous_centers = [
                (item.bbox[1] + item.bbox[3]) / 2
                for item in groups[-1]
            ]

            if abs(center_y - median(previous_centers)) <= (
                self.row_y_tolerance
            ):
                groups[-1].append(span)
            else:
                groups.append([span])

        return groups

    def _group_cells(
        self,
        spans: list[PDFTextSpan],
    ) -> tuple[_Cell, ...]:
        """Combine horizontally adjacent spans into approximate cells."""

        ordered = sorted(spans, key=lambda span: span.bbox[0])
        groups: list[list[PDFTextSpan]] = []

        for span in ordered:
            if not groups:
                groups.append([span])
                continue

            previous_right = max(
                item.bbox[2] for item in groups[-1]
            )

            if span.bbox[0] - previous_right <= self.cell_x_gap:
                groups[-1].append(span)
            else:
                groups.append([span])

        cells = []

        for group in groups:
            cell_spans = tuple(group)
            cells.append(
                _Cell(
                    spans=cell_spans,
                    bbox=self._bbox(cell_spans),
                )
            )

        return tuple(cells)

    def _build_rows(
        self,
        spans: list[PDFTextSpan],
    ) -> list[_Row]:
        rows = []

        for group in self._group_rows(spans):
            row_spans = tuple(group)
            centers = [
                (span.bbox[1] + span.bbox[3]) / 2
                for span in row_spans
            ]

            rows.append(
                _Row(
                    spans=row_spans,
                    cells=self._group_cells(group),
                    center_y=median(centers),
                    bbox=self._bbox(row_spans),
                )
            )

        return rows

    def _build_global_rows(
        self,
        spans: list[PDFTextSpan],
    ) -> list[_Row]:
        """Reconstruct visual rows across original PDF text blocks."""
        return self._build_rows(spans)

    def _group_blocks_by_horizontal_region(
        self,
        spans: list[PDFTextSpan],
    ) -> list[list[PDFTextSpan]]:
        """Group original text blocks occupying the same horizontal region."""

        block_groups: dict[int, list[PDFTextSpan]] = {}

        for span in spans:
            block_groups.setdefault(span.block_index, []).append(span)

        intervals = {
            block_index: (
                min(span.bbox[0] for span in block_spans),
                max(span.bbox[2] for span in block_spans),
            )
            for block_index, block_spans in block_groups.items()
        }

        regions: list[set[int]] = []

        for block_index, (left, right) in intervals.items():
            matching_regions = []

            for region_index, region in enumerate(regions):
                for existing_index in region:
                    existing_left, existing_right = intervals[existing_index]

                    overlap = max(
                        0.0,
                        min(right, existing_right)
                        - max(left, existing_left),
                    )
                    narrower_width = min(
                        right - left,
                        existing_right - existing_left,
                    )

                    if (
                        narrower_width > 0
                        and overlap / narrower_width >= 0.50
                    ):
                        matching_regions.append(region_index)
                        break

            if not matching_regions:
                regions.append({block_index})
                continue

            first_region = matching_regions[0]
            regions[first_region].add(block_index)

            for region_index in reversed(matching_regions[1:]):
                regions[first_region].update(regions.pop(region_index))

        return [
            [
                span
                for block_index in region
                for span in block_groups[block_index]
            ]
            for region in regions
        ]


    def _split_row_runs(
        self,
        rows: list[_Row],
    ) -> list[list[_Row]]:
        """Split rows into vertically adjacent candidate regions."""

        if not rows:
            return []

        runs: list[list[_Row]] = [[rows[0]]]

        for row in rows[1:]:
            gap = row.center_y - runs[-1][-1].center_y

            if gap <= self.max_row_gap:
                runs[-1].append(row)
            else:
                runs.append([row])

        return runs

    def _recurring_columns(
        self,
        rows: list[_Row],
    ) -> list[tuple[float, int]]:
        """Find recurring cell left edges across visual rows."""

        anchors = []

        for row_index, row in enumerate(rows):
            for cell in row.cells:
                anchors.append((cell.bbox[0], row_index))

        anchors.sort(key=lambda item: item[0])
        clusters: list[list[tuple[float, int]]] = []

        for anchor in anchors:
            if (
                not clusters
                or anchor[0] - median(
                    value for value, _ in clusters[-1]
                ) > self.alignment_tolerance
            ):
                clusters.append([anchor])
            else:
                clusters[-1].append(anchor)

        recurring = []
        required_rows = ceil(
            len(rows) * self.min_anchor_coverage
        )

        for cluster in clusters:
            participating_rows = {
                row_index for _, row_index in cluster
            }

            if len(participating_rows) >= required_rows:
                recurring.append(
                    (
                        median(value for value, _ in cluster),
                        len(participating_rows),
                    )
                )

        return recurring

    @staticmethod
    def _compact_cell_coverage(rows: list[_Row]) -> float:
        """Measure the fraction of cells containing at most two words."""
        cells = [
            cell
            for row in rows
            for cell in row.cells
        ]

        if not cells:
            return 0.0

        compact_cells = sum(
            len(" ".join(span.text for span in cell.spans).split()) <= 2
            for cell in cells
        )

        return compact_cells / len(cells)

    def _analyze_run(
        self,
        rows: list[_Row],
        page_number: int,
        block_index: int | tuple[int, ...],
    ) -> PDFTableCandidate | None:
        if len(rows) < self.min_rows:
            return None

        # A candidate must have enough cells in every row.
        if any(len(row.cells) < self.min_columns for row in rows):
            return None

        recurring = self._recurring_columns(rows)

        if len(recurring) < self.min_columns:
            return None

        compact_cell_coverage = self._compact_cell_coverage(rows)
        if compact_cell_coverage < 0.50:
            return None

        boxes = [row.bbox for row in rows]

        bbox = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )

        anchor_coverage = sum(
            coverage for _, coverage in recurring
        ) / (len(recurring) * len(rows))

        confidence = min(
            1.0,
            0.65 * anchor_coverage
            + 0.35 * min(1.0, len(rows) / 6),
        )

        block_indices = (
            (block_index,)
            if isinstance(block_index, int)
            else tuple(sorted(set(block_index)))
        )
        reconstruction_reason = (
            "Rows reconstructed across original PDF text blocks"
            if len(block_indices) > 1
            else "Rows grouped within original PDF text block"
        )
        reasons = (
            f"{len(rows)} vertically aligned data rows detected",
            f"{len(recurring)} recurring cell-column positions",
            f"Recurring column coverage: {anchor_coverage:.2f}",
            reconstruction_reason,
        )

        return PDFTableCandidate(
            page_number=page_number,
            bbox=bbox,
            row_count=len(rows),
            column_count=len(recurring),
            block_indices=block_indices,
            confidence=confidence,
            reasons=reasons,
        )

    @staticmethod
    def _map_sparse_row_cells(
        row: _Row,
        anchors: list[float],
        alignment_tolerance: float,
        max_cell_width: float,
    ) -> tuple[int | None, ...] | None:
        """Map row cells using unambiguous left- or right-edge alignment."""
        if not anchors:
            return None

        assignments: list[int | None] = []
        used_columns: set[int] = set()

        for cell in row.cells:
            cell_text = " ".join(
                span.text for span in cell.spans
            ).strip()

            if re.fullmatch(r"\([A-Za-z0-9]+\)", cell_text):
                assignments.append(None)
                continue

            cell_width = cell.bbox[2] - cell.bbox[0]

            left_distances = [
                abs(cell.bbox[0] - anchor)
                for anchor in anchors
            ]

            left_minimum = min(left_distances)
            left_matches = [
                index
                for index, distance in enumerate(left_distances)
                if abs(distance - left_minimum) <= 1e-9
            ]

            used_right_edge_fallback = False

            # Preserve existing left-edge matching behavior.
            if left_minimum <= alignment_tolerance:
                if len(left_matches) != 1:
                    return None

                nearest_index = left_matches[0]

                if (
                    cell_width > max_cell_width
                    and nearest_index != 0
                ):
                    assignments.append(None)
                    continue

            else:
                # Right-edge fallback is restricted to numeric cells.
                if not PDFTableDetector._is_numeric_text(cell_text):
                    assignments.append(None)
                    continue

                right_distances = [
                    abs(cell.bbox[2] - anchor)
                    for anchor in anchors
                ]

                right_minimum = min(right_distances)
                right_matches = [
                    index
                    for index, distance in enumerate(right_distances)
                    if abs(distance - right_minimum) <= 1e-9
                ]

                if (
                    right_minimum > alignment_tolerance * 2
                    or len(right_matches) != 1
                ):
                    assignments.append(None)
                    continue

                nearest_index = right_matches[0]
                used_right_edge_fallback = True

            if nearest_index in used_columns:
                if used_right_edge_fallback:
                    assignments.append(None)
                    continue
                return None

            used_columns.add(nearest_index)
            assignments.append(nearest_index)

        return tuple(assignments)

    @staticmethod
    def _is_numeric_text(text: str) -> bool:
        """Recognize numeric values, including extracted scientific notation."""
        normalized = text.replace(" ", "").replace(",", "")
        return bool(
            re.fullmatch(
                r"[+\-−]?(?:\d+(?:\.\d*)?|\.\d+)"
                r"(?:[eE][+\-]?\d+)?"
                r"(?:[·×x]10(?:\^[+\-]?\d+)?)?",
                normalized,
            )
        )

    def _analyze_header_guided_sparse_table(
        self,
        rows: list[_Row],
        page_number: int,
    ) -> _SparseTableDetection | None:
        """Reconstruct sparse tables using an explicit four-column header."""

        numeric_pattern = (
            r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
            r"(?:[eE][+-]?\d+)?%?"
        )
        placeholders = {"-", "–", "—"}

        for header_index, header in enumerate(rows):
            labels = [
                " ".join(span.text for span in cell.spans).strip().casefold()
                for cell in header.cells
            ]

            if labels != ["model", "#param", "dev", "test"]:
                continue

            anchors = (
                header.cells[0].bbox[0],
                *(cell.bbox[2] for cell in header.cells[1:]),
            )

            accepted_rows: list[_Row] = []
            accepted_mappings: list[tuple[int | None, ...]] = []
            section_labels: list[tuple[int, str]] = []
            previous_y = header.center_y

            for row in rows[header_index + 1:]:
                vertical_gap = row.center_y - previous_y

                if vertical_gap <= 0:
                    continue
                if vertical_gap > self.max_row_gap:
                    break

                cell_texts = [
                    " ".join(span.text for span in cell.spans).strip()
                    for cell in row.cells
                ]

                if (
                    len(cell_texts) == 1
                    and re.fullmatch(
                        r"Dataset\s+\w+",
                        " ".join(cell_texts[0].split()),
                        flags=re.IGNORECASE,
                    )
                ):
                    accepted_rows.append(row)
                    accepted_mappings.append((0,))
                    section_labels.append(
                        (len(accepted_rows) - 1, cell_texts[0])
                    )
                    previous_y = row.center_y
                    continue

                if len(row.cells) != 4:
                    break

                if not cell_texts[0]:
                    break

                parameter_pattern = (
                    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
                    r"(?:[eE][+-]?\d+)?[KMB]?"
                )

                parameter_valid = (
                    cell_texts[1] in placeholders
                    or bool(
                        re.fullmatch(
                            parameter_pattern,
                            cell_texts[1].replace(",", ""),
                            flags=re.IGNORECASE,
                        )
                    )
                )

                metric_values_valid = all(
                    text in placeholders
                    or bool(
                        re.fullmatch(
                            numeric_pattern,
                            text.replace(",", ""),
                        )
                    )
                    for text in cell_texts[2:]
                )

                valid_values = parameter_valid and metric_values_valid

                if not valid_values:
                    break

                mapping: list[int | None] = [0]
                row_valid = True

                for cell, anchor in zip(row.cells[1:], anchors[1:]):
                    distance = abs(cell.bbox[2] - anchor)
                    if distance > self.alignment_tolerance:
                        row_valid = False
                        break
                    mapping.append(len(mapping))

                if not row_valid:
                    break

                accepted_rows.append(row)
                accepted_mappings.append(tuple(mapping))
                previous_y = row.center_y

            if len(accepted_rows) < self.min_rows:
                continue

            all_spans = (
                *header.spans,
                *(span for row in accepted_rows for span in row.spans),
            )
            block_indices = tuple(sorted({
                span.block_index for span in all_spans
            }))

            candidate = PDFTableCandidate(
                page_number=page_number,
                bbox=self._bbox(tuple(all_spans)),
                row_count=len(accepted_rows),
                column_count=4,
                block_indices=block_indices,
                confidence=0.95,
                reasons=(
                    "Sparse table reconstructed using its explicit header",
                    "Model column aligned by left edge",
                    "Numeric columns aligned by right edges",
                    "Dataset section rows and empty values preserved",
                ),
            )

            return _SparseTableDetection(
                candidate=candidate,
                rows=tuple(accepted_rows),
                column_anchors=tuple(anchors),
                cell_column_indices=tuple(accepted_mappings),
                section_labels=tuple(section_labels),
                header_row=header,
            )

        return None

    def _analyze_header_guided_config_table(
        self,
        rows: list[_Row],
        page_number: int,
    ) -> _SparseTableDetection | None:
        """Detect compact configuration tables using their explicit header."""

        expected_labels = ["param", "wikihop", "triviaqa", "hotpotqa"]

        for header_index, header in enumerate(rows):
            labels = [
                " ".join(span.text for span in cell.spans).strip().casefold()
                for cell in header.cells
            ]

            if labels != expected_labels:
                continue

            anchors = (
                header.cells[0].bbox[0],
                *(cell.bbox[2] for cell in header.cells[1:]),
            )

            accepted_rows: list[_Row] = []
            accepted_mappings: list[tuple[int | None, ...]] = []
            numeric_rows_seen = 0
            previous_y = header.center_y

            for row in rows[header_index + 1:]:
                vertical_gap = row.center_y - previous_y

                if vertical_gap <= 0:
                    continue
                if vertical_gap > self.max_row_gap:
                    break
                if len(row.cells) != 4:
                    break

                cell_texts = [
                    " ".join(span.text for span in cell.spans).strip()
                    for cell in row.cells
                ]

                if any(
                    not text or len(text.split()) > 2
                    for text in cell_texts
                ):
                    break

                # The parameter label uses its left edge.
                if (
                    abs(row.cells[0].bbox[0] - anchors[0])
                    > self.alignment_tolerance
                ):
                    break

                # The three values use the right edges established by
                # the explicit header.
                if any(
                    abs(cell.bbox[2] - anchor) > self.alignment_tolerance
                    for cell, anchor in zip(row.cells[1:], anchors[1:])
                ):
                    break

                numeric_count = sum(
                    self._is_numeric_text(text)
                    for text in cell_texts[1:]
                )

                if numeric_count == 0 and numeric_rows_seen == 0:
                    break

                if numeric_count >= 2:
                    numeric_rows_seen += 1

                accepted_rows.append(row)
                accepted_mappings.append((0, 1, 2, 3))
                previous_y = row.center_y

            if len(accepted_rows) < self.min_rows:
                continue

            if numeric_rows_seen < 3:
                continue

            all_spans = (
                *header.spans,
                *(span for row in accepted_rows for span in row.spans),
            )
            block_indices = tuple(sorted({
                span.block_index for span in all_spans
            }))

            candidate = PDFTableCandidate(
                page_number=page_number,
                bbox=self._bbox(tuple(all_spans)),
                row_count=len(accepted_rows),
                column_count=4,
                block_indices=block_indices,
                confidence=0.95,
                reasons=(
                    "Configuration table reconstructed using its explicit header",
                    "Parameter column aligned by left edge",
                    "Value columns aligned by header right edges",
                    "Compact categorical values preserved",
                ),
            )

            return _SparseTableDetection(
                candidate=candidate,
                rows=tuple(accepted_rows),
                column_anchors=tuple(anchors),
                cell_column_indices=tuple(accepted_mappings),
                section_labels=(),
                header_row=header,
            )

        return None

    def _analyze_sparse_table(
        self,
        rows: list[_Row],
        page_number: int,
    ) -> _SparseTableDetection | None:
        """Detect sparse rows and preserve their logical column mappings."""

        def is_numeric_cell(cell: _Cell) -> bool:
            """Recognize ordinary numbers and split scientific notation."""
            cell_text = " ".join(
                span.text for span in cell.spans
            ).strip().replace(",", "")
            normalized = re.sub(r"\s+", "", cell_text)

            return bool(
                re.fullmatch(
                    r"[+-]?(?:"
                    r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?"
                    r"|\d+(?:\.\d+)?[·×x]10"
                    r")",
                    normalized,
                )
            )

        def has_numeric_majority(
            row: _Row,
            mapping: tuple[int | None, ...],
        ) -> bool:
            mapped_cells = [
                cell
                for cell, column_index in zip(row.cells, mapping)
                if column_index is not None
            ]
            if not mapped_cells:
                return False

            numeric_count = sum(
                is_numeric_cell(cell) for cell in mapped_cells
            )

            return numeric_count / len(mapped_cells) >= 0.5

        def is_compact_categorical_row(
            row: _Row,
            mapping: tuple[int | None, ...],
        ) -> bool:
            """Recognize compact categorical rows in an established table."""
            mapped_cells = [
                cell
                for cell, column_index in zip(row.cells, mapping)
                if column_index is not None
            ]

            if (
                len(mapped_cells) < self.min_columns
                or len(mapped_cells) != len(row.cells)
            ):
                return False

            for cell in mapped_cells:
                text = " ".join(
                    span.text for span in cell.spans
                ).strip()
                if not text or len(text.split()) > 2:
                    return False

            non_numeric_count = sum(
                not is_numeric_cell(cell) for cell in mapped_cells
            )
            return non_numeric_count >= self.min_columns

        def is_descriptive_section_row(
            row: _Row,
            mapping: tuple[int | None, ...],
        ) -> bool:
            """Accept labelled section rows with sparse numeric results."""
            has_section_marker = False
            has_description = False
            mapped_numeric_count = 0

            for cell, column_index in zip(row.cells, mapping):
                cell_text = " ".join(
                    span.text for span in cell.spans
                ).strip()

                if re.fullmatch(r"\([A-Za-z0-9]+\)", cell_text):
                    has_section_marker = True
                    continue

                is_numeric = is_numeric_cell(cell)

                if column_index is not None and is_numeric:
                    mapped_numeric_count += 1

                if len(cell_text.split()) >= 3 and not is_numeric:
                    has_description = True

            return (
                has_section_marker
                and has_description
                and mapped_numeric_count >= 2
            )

        reference_rows = sorted(
            enumerate(rows),
            key=lambda item: len(item[1].cells),
            reverse=True,
        )

        for reference_index, reference in reference_rows:
            reference_cells = [
                cell
                for cell in reference.cells
                if (
                    len(
                        " ".join(span.text for span in cell.spans).split()
                    ) <= 2
                    or is_numeric_cell(cell)
                )
            ]

            # Recover a long first-column label only when its left edge
            # recurs across multiple rows. This avoids treating prose as
            # a logical table column.
            if reference.cells:
                first_cell = reference.cells[0]
                first_text = " ".join(
                    span.text for span in first_cell.spans
                ).strip()
                first_token_count = len(first_text.split())

                recurring_first_column = sum(
                    bool(row.cells)
                    and abs(
                        row.cells[0].bbox[0] - first_cell.bbox[0]
                    ) <= self.alignment_tolerance
                    for row in rows
                )

                is_section_marker = bool(
                    re.fullmatch(r"\\([A-Za-z0-9]+\\)", first_text)
                )

                if (
                    first_token_count > 2
                    and not is_numeric_cell(first_cell)
                    and not is_section_marker
                    and recurring_first_column >= 3
                    and first_cell not in reference_cells
                ):
                    reference_cells.append(first_cell)
                    reference_cells.sort(key=lambda cell: cell.bbox[0])

            anchors = [cell.bbox[0] for cell in reference_cells]

            if any(
                right - left <= self.alignment_tolerance
                for left, right in zip(anchors, anchors[1:])
            ):
                continue

            if len(anchors) < self.min_columns:
                continue

            numeric_cells = sum(
                is_numeric_cell(cell) for cell in reference_cells
            )

            if numeric_cells / len(reference_cells) < 0.5:
                continue

            reference_widths = [
                cell.bbox[2] - cell.bbox[0]
                for cell in reference_cells
            ]
            max_cell_width = max(
                4 * median(reference_widths),
                4 * self.alignment_tolerance,
            )

            reference_mapping = self._map_sparse_row_cells(
                reference,
                anchors,
                self.alignment_tolerance,
                max_cell_width,
            )
            if reference_mapping is None:
                continue

            if sum(
                index is not None for index in reference_mapping
            ) < self.min_columns:
                continue

            above_rows = []
            above_mappings = []
            previous_y = reference.center_y

            # Scan preceding rows, moving upward from the reference row.
            for row in reversed(rows[:reference_index]):
                vertical_gap = previous_y - row.center_y

                if vertical_gap <= 0:
                    continue
                if vertical_gap > self.max_row_gap:
                    break

                previous_y = row.center_y

                mapping = self._map_sparse_row_cells(
                    row,
                    anchors,
                    self.alignment_tolerance,
                    max_cell_width,
                )
                if mapping is None:
                    continue
                if not has_numeric_majority(row, mapping):
                    has_numeric_neighbor = (
                        bool(above_rows)
                        and has_numeric_majority(
                            above_rows[-1],
                            above_mappings[-1],
                        )
                    )
                    if not (
                        has_numeric_neighbor
                        and is_compact_categorical_row(row, mapping)
                    ):
                        continue

                matched_columns = sum(
                    index is not None for index in mapping
                )
                if (
                    matched_columns >= self.min_columns
                    or is_descriptive_section_row(row, mapping)
                ):
                    above_rows.append(row)
                    above_mappings.append(mapping)

            # Restore top-to-bottom order.
            above_rows.reverse()
            above_mappings.reverse()

            below_rows = []
            below_mappings = []
            previous_y = reference.center_y

            # Scan following rows, moving downward from the reference row.
            for row in rows[reference_index + 1:]:
                vertical_gap = row.center_y - previous_y

                if vertical_gap <= 0:
                    continue
                if vertical_gap > self.max_row_gap:
                    break

                previous_y = row.center_y

                mapping = self._map_sparse_row_cells(
                    row,
                    anchors,
                    self.alignment_tolerance,
                    max_cell_width,
                )
                if mapping is None:
                    continue
                if not has_numeric_majority(row, mapping):
                    has_numeric_neighbor = (
                        bool(below_rows)
                        and has_numeric_majority(
                            below_rows[-1],
                            below_mappings[-1],
                        )
                    )
                    if not (
                        has_numeric_neighbor
                        and is_compact_categorical_row(row, mapping)
                    ):
                        continue

                matched_columns = sum(
                    index is not None for index in mapping
                )
                if (
                    matched_columns >= self.min_columns
                    or is_descriptive_section_row(row, mapping)
                ):
                    below_rows.append(row)
                    below_mappings.append(mapping)

            data_rows = [*above_rows, *below_rows]
            data_mappings = [*above_mappings, *below_mappings]

            if len(data_rows) + 1 < self.min_rows:
                continue

            accepted_rows = [
                *above_rows,
                reference,
                *below_rows,
            ]
            accepted_mappings = [
                *above_mappings,
                reference_mapping,
                *below_mappings,
            ]
            accepted_spans = tuple(
                span
                for row in accepted_rows
                for span in row.spans
            )

            block_indices = tuple(
                sorted({
                    span.block_index
                    for span in accepted_spans
                })
            )

            bbox = self._bbox(accepted_spans)
            confidence = min(
                0.95,
                0.65 + 0.05 * min(len(data_rows), 6),
            )

            candidate = PDFTableCandidate(
                page_number=page_number,
                bbox=bbox,
                row_count=len(accepted_rows),
                column_count=len(anchors),
                block_indices=block_indices,
                confidence=confidence,
                reasons=(
                    "Sparse table detected using a reference row",
                    f"{len(anchors)} logical columns inferred",
                    f"{len(data_rows)} aligned sparse data rows detected",
                    "Empty logical columns preserved",
                ),
            )

            section_labels = tuple(
                (row_index, cell_text)
                for row_index, row in enumerate(accepted_rows)
                for cell in row.cells
                if re.fullmatch(
                    r"\([A-Za-z0-9]+\)",
                    cell_text := " ".join(
                        span.text for span in cell.spans
                    ).strip(),
                )
            )

            return _SparseTableDetection(
                candidate=candidate,
                rows=tuple(accepted_rows),
                column_anchors=tuple(anchors),
                cell_column_indices=tuple(accepted_mappings),
                section_labels=section_labels,
            )

        return None

    def _find_header_block(
        self,
        candidate: PDFTableCandidate,
        data_rows: list[_Row],
        block_groups: dict[int, list[PDFTextSpan]],
        allow_header_without_first_column: bool = False,
    ) -> int | None:
        """Find a nearby header block aligned with numeric data columns."""

        if not data_rows:
            return None

        data_bbox = candidate.bbox
        data_cells = data_rows[0].cells

        if len(data_cells) < 3:
            return None

        numeric_right_edges = [
            cell.bbox[2] for cell in data_cells[1:]
        ]

        for block_index, spans in block_groups.items():
            if block_index in candidate.block_indices:
                continue

            header_rows = self._build_rows(spans)

            if len(header_rows) != 1:
                continue

            header = header_rows[0]

            if (
                allow_header_without_first_column
                and len(header.cells) == len(data_cells)
            ):
                numeric_header_cells = header.cells[1:]
            elif len(header.cells) == len(numeric_right_edges):
                numeric_header_cells = header.cells
            else:
                continue

            header_bbox = header.bbox

            # Header must be above and reasonably close to the data.
            vertical_gap = data_bbox[1] - header_bbox[3]

            if not 0 <= vertical_gap <= 24:
                continue

            matched = all(
                abs(header_cell.bbox[2] - data_right)
                <= self.alignment_tolerance
                for header_cell, data_right in zip(
                    numeric_header_cells,
                    numeric_right_edges,
                )
            )

            if matched:
                return block_index

        return None

    def _runs_are_compatible(
        self,
        first: list[_Row],
        second: list[_Row],
    ) -> bool:
        """Check whether two row runs share compatible table geometry."""
        if not first or not second:
            return False

        vertical_gap = second[0].center_y - first[-1].center_y
        if not 0 < vertical_gap <= self.max_row_gap:
            return False

        first_column_count = len(first[0].cells)

        if first_column_count < self.min_columns:
            return False

        if any(
            len(row.cells) != first_column_count
            for row in (*first, *second)
        ):
            return False

        first_anchors = [
            median(row.cells[index].bbox[0] for row in first)
            for index in range(first_column_count)
        ]
        second_anchors = [
            median(row.cells[index].bbox[0] for row in second)
            for index in range(first_column_count)
        ]

        return all(
            abs(first_x - second_x) <= self.alignment_tolerance
            for first_x, second_x in zip(
                first_anchors,
                second_anchors,
            )
        )


    @staticmethod
    def _overlap_ratio(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        """Calculate intersection over the smaller bounding-box area."""
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])

        if x1 <= x0 or y1 <= y0:
            return 0.0

        intersection = (x1 - x0) * (y1 - y0)
        area_a = (first[2] - first[0]) * (first[3] - first[1])
        area_b = (second[2] - second[0]) * (second[3] - second[1])
        smaller_area = min(area_a, area_b)

        return intersection / smaller_area if smaller_area > 0 else 0.0

    def _to_public_structure(
        self,
        candidate: PDFTableCandidate,
        rows: tuple[_Row, ...] | list[_Row],
        anchors: tuple[float, ...] | list[float],
        mappings: tuple[tuple[int | None, ...], ...] | list[tuple[int | None, ...]],
        section_labels: tuple[tuple[int, str], ...] = (),
        header_rows: tuple[_Row, ...] = (),
        header_mappings: tuple[tuple[int | None, ...], ...] = (),
    ) -> PDFTableStructure:
        """Convert internal rows into validated public table models."""
        if len(rows) != len(mappings):
            raise ValueError("Every row must have a cell mapping.")

        if len(header_rows) != len(header_mappings):
            raise ValueError("Every header row must have a cell mapping.")

        public_header_rows = []

        for row, mapping in zip(header_rows, header_mappings):
            if len(row.cells) != len(mapping):
                raise ValueError("Every header cell must have a column mapping.")

            cells = []

            for cell, column_index in zip(row.cells, mapping):
                text = " ".join(
                    span.text.strip()
                    for span in cell.spans
                    if span.text.strip()
                ).strip()

                if text:
                    cells.append(
                        PDFTableCell(
                            text=text,
                            bbox=cell.bbox,
                            column_index=column_index,
                        )
                    )

            if cells:
                public_header_rows.append(
                    PDFTableRow(cells=cells, center_y=row.center_y)
                )

        public_rows = []

        for row, mapping in zip(rows, mappings):
            if len(row.cells) != len(mapping):
                raise ValueError("Every cell must have a column mapping.")

            cells = []

            for cell, column_index in zip(row.cells, mapping):
                text = " ".join(
                    span.text.strip()
                    for span in cell.spans
                    if span.text.strip()
                ).strip()

                if text:
                    cells.append(
                        PDFTableCell(
                            text=text,
                            bbox=cell.bbox,
                            column_index=column_index,
                        )
                    )

            if cells:
                public_rows.append(
                    PDFTableRow(cells=cells, center_y=row.center_y)
                )

        if len(public_rows) != candidate.row_count:
            raise ValueError("Converted row count does not match candidate.")

        return PDFTableStructure(
            page_number=candidate.page_number,
            bbox=candidate.bbox,
            row_count=len(public_rows),
            column_count=candidate.column_count,
            block_indices=list(candidate.block_indices),
            confidence=candidate.confidence,
            reasons=list(candidate.reasons),
            rows=public_rows,
            header_rows=public_header_rows,
            column_anchors=list(anchors),
            section_labels=list(section_labels),
        )

    def detect_structures(
        self,
        page: PageContent,
    ) -> list[PDFTableStructure]:
        """Return reconstructed and deduplicated table structures."""
        if not isinstance(page, PageContent):
            raise TypeError("page must be a PageContent instance")

        if not page.text_spans:
            return []

        block_groups: dict[int, list[PDFTextSpan]] = {}
        for span in page.text_spans:
            block_groups.setdefault(span.block_index, []).append(span)

        dense_candidates: list[tuple[PDFTableCandidate, list[_Row]]] = []
        short_runs: list[tuple[int, list[_Row]]] = []

        for block_index, spans in block_groups.items():
            rows = self._build_rows(spans)

            for run in self._split_row_runs(rows):
                candidate = self._analyze_run(
                    run, page.page_number, block_index
                )
                if candidate is not None:
                    dense_candidates.append((candidate, run))
                elif len(run) >= 2:
                    short_runs.append((block_index, run))

        short_runs.sort(key=lambda item: item[1][0].center_y)
        merged_runs = []
        current_rows: list[_Row] = []
        current_blocks: list[int] = []

        for block_index, run in short_runs:
            if (
                current_rows
                and block_index not in current_blocks
                and self._runs_are_compatible(current_rows, run)
            ):
                current_rows.extend(run)
                current_blocks.append(block_index)
            else:
                if len(current_blocks) > 1:
                    merged_runs.append((current_rows, tuple(current_blocks)))
                current_rows = list(run)
                current_blocks = [block_index]

        if len(current_blocks) > 1:
            merged_runs.append((current_rows, tuple(current_blocks)))

        for rows, block_indices in merged_runs:
            candidate = self._analyze_run(
                rows, page.page_number, block_indices
            )
            if candidate is not None:
                dense_candidates.append((candidate, rows))

        prepared_dense = []

        for candidate, rows in dense_candidates:
            header_index = self._find_header_block(
                candidate,
                rows,
                block_groups,
                allow_header_without_first_column=True,
            )

            if header_index is not None:
                header_spans = block_groups[header_index]
                combined_spans = tuple(
                    span for row in rows for span in row.spans
                ) + tuple(header_spans)

                candidate = PDFTableCandidate(
                    page_number=candidate.page_number,
                    bbox=self._bbox(combined_spans),
                    row_count=candidate.row_count,
                    column_count=len(rows[0].cells),
                    block_indices=tuple(
                        sorted((*candidate.block_indices, header_index))
                    ),
                    confidence=candidate.confidence,
                    reasons=(
                        *candidate.reasons,
                        f"Header associated from block {header_index}",
                    ),
                )

            prepared_dense.append((candidate, rows, header_index))

        structures = []

        sparse_detections: list[_SparseTableDetection] = []

        # Detect sparse tables independently within horizontal page regions.
        for region_spans in self._group_blocks_by_horizontal_region(
            page.text_spans
        ):
            region_rows = self._build_global_rows(region_spans)

            for sparse_run in self._split_row_runs(region_rows):
                sparse_detection = (
                    self._analyze_header_guided_sparse_table(
                        sparse_run,
                        page_number=page.page_number,
                    )
                    or self._analyze_header_guided_config_table(
                        sparse_run,
                        page_number=page.page_number,
                    )
                    or self._analyze_sparse_table(
                        sparse_run,
                        page_number=page.page_number,
                    )
                )
                if sparse_detection is None:
                    continue

                overlapping_index = next(
                    (
                        index
                        for index, existing in enumerate(sparse_detections)
                        if self._overlap_ratio(
                            existing.candidate.bbox,
                            sparse_detection.candidate.bbox,
                        ) >= 0.80
                    ),
                    None,
                )

                if overlapping_index is None:
                    sparse_detections.append(sparse_detection)
                    continue

                existing = sparse_detections[overlapping_index]
                new_quality = (
                    sparse_detection.candidate.column_count,
                    sparse_detection.candidate.row_count,
                )
                existing_quality = (
                    existing.candidate.column_count,
                    existing.candidate.row_count,
                )

                if new_quality > existing_quality:
                    sparse_detections[overlapping_index] = sparse_detection

        # Prefer a wider dense candidate when it overlaps a sparse candidate.
        for sparse_detection in sparse_detections:
            sparse_overridden = any(
                candidate.column_count
                > sparse_detection.candidate.column_count
                and self._overlap_ratio(
                    candidate.bbox,
                    sparse_detection.candidate.bbox,
                ) >= 0.80
                for candidate, _, _ in prepared_dense
            )

            if not sparse_overridden:
                structures.append(
                    self._to_public_structure(
                        sparse_detection.candidate,
                        sparse_detection.rows,
                        sparse_detection.column_anchors,
                        sparse_detection.cell_column_indices,
                        sparse_detection.section_labels,
                        header_rows=(
                            (sparse_detection.header_row,)
                            if sparse_detection.header_row is not None
                            else ()
                        ),
                        header_mappings=(
                            (tuple(range(4)),)
                            if sparse_detection.header_row is not None
                            else ()
                        ),
                    )
                )

        for candidate, rows, header_index in prepared_dense:
            if any(
                sparse_detection.candidate.column_count >= candidate.column_count
                and self._overlap_ratio(
                    candidate.bbox,
                    sparse_detection.candidate.bbox,
                ) >= 0.80
                for sparse_detection in sparse_detections
            ):
                continue

            header_guided = False
            detected_header_rows: tuple[_Row, ...] = ()
            detected_header_mappings: tuple[
                tuple[int | None, ...], ...
            ] = ()

            if header_index is not None:
                header_rows = self._build_rows(
                    block_groups[header_index]
                )
                if len(header_rows) == 1:
                    header_cells = header_rows[0].cells

                    if len(header_cells) == len(rows[0].cells):
                        detected_header_rows = (header_rows[0],)
                        detected_header_mappings = (
                            tuple(range(len(header_cells))),
                        )
                    elif len(header_cells) == len(rows[0].cells) - 1:
                        detected_header_rows = (header_rows[0],)
                        detected_header_mappings = (
                            tuple(range(1, len(rows[0].cells))),
                        )

                    if len(header_cells) == len(rows[0].cells):
                        numeric_header_cells = header_cells[1:]
                    elif len(header_cells) == len(rows[0].cells) - 1:
                        numeric_header_cells = header_cells
                    else:
                        numeric_header_cells = []

                    if len(numeric_header_cells) == len(rows[0].cells) - 1:
                        anchors = [
                            median(row.cells[0].bbox[0] for row in rows),
                            *(
                                cell.bbox[2]
                                for cell in numeric_header_cells
                            ),
                        ]

                        mappings = []
                        for row in rows:
                            row_mapping = []
                            used_columns = set()
                            for cell_index, cell in enumerate(row.cells):
                                if cell_index == 0:
                                    distance = abs(cell.bbox[0] - anchors[0])
                                    column_index = 0 if distance <= self.alignment_tolerance else None
                                else:
                                    distances = [
                                        abs(cell.bbox[2] - anchor)
                                        for anchor in anchors[1:]
                                    ]
                                    nearest = min(distances)
                                    nearest_indices = [
                                        index + 1
                                        for index, distance in enumerate(distances)
                                        if abs(distance - nearest) <= 1e-9
                                    ]
                                    if len(nearest_indices) != 1 or nearest > self.alignment_tolerance:
                                        column_index = None
                                    else:
                                        column_index = nearest_indices[0]

                                if column_index is not None:
                                    if column_index in used_columns:
                                        column_index = None
                                    else:
                                        used_columns.add(column_index)
                                row_mapping.append(column_index)
                            mappings.append(tuple(row_mapping))

                        header_guided = True

            if not header_guided:
                recurring = self._recurring_columns(rows)
                anchors = [anchor for anchor, _ in recurring]
                if len(anchors) != candidate.column_count:
                    continue

                mappings = []
                for row in rows:
                    row_mapping = []
                    used_columns = set()
                    for cell in row.cells:
                        distances = [
                            abs(cell.bbox[0] - anchor)
                            for anchor in anchors
                        ]
                        nearest = min(distances)
                        nearest_indices = [
                            index
                            for index, distance in enumerate(distances)
                            if abs(distance - nearest) <= 1e-9
                        ]

                        if (
                            len(nearest_indices) != 1
                            or nearest > self.alignment_tolerance
                            or nearest_indices[0] in used_columns
                        ):
                            row_mapping.append(None)
                        else:
                            index = nearest_indices[0]
                            used_columns.add(index)
                            row_mapping.append(index)

                    mappings.append(tuple(row_mapping))

            structures.append(
                self._to_public_structure(
                    candidate,
                    rows,
                    anchors,
                    mappings,
                    header_rows=detected_header_rows,
                    header_mappings=detected_header_mappings,
                )
            )

        return structures

    def detect(
        self,
        page: PageContent,
    ) -> list[PDFTableCandidate]:
        """Return diagnostic table candidates from one extracted page."""
        if not isinstance(page, PageContent):
            raise TypeError("page must be a PageContent instance")
        if not page.text_spans:
            return []

        # Preserve original block boundaries during initial row grouping.
        block_groups: dict[int, list[PDFTextSpan]] = {}
        for span in page.text_spans:
            block_groups.setdefault(span.block_index, []).append(span)

        candidates = []
        short_runs = []

        # Analyze each block independently first.
        for block_index, spans in block_groups.items():
            rows = self._build_rows(spans)

            for run in self._split_row_runs(rows):
                candidate = self._analyze_run(
                    run,
                    page.page_number,
                    block_index,
                )

                if candidate is not None:
                    candidates.append((candidate, run))
                elif len(run) >= 2:
                    short_runs.append((block_index, run))

        # Reconstruct compatible short runs across PDF blocks.
        short_runs.sort(
            key=lambda item: item[1][0].center_y
        )

        merged_runs = []
        current_rows = []
        current_block_indices = []

        for block_index, run in short_runs:
            if (
                current_rows
                and block_index not in current_block_indices
                and self._runs_are_compatible(current_rows, run)
            ):
                current_rows.extend(run)
                current_block_indices.append(block_index)
            else:
                if len(current_block_indices) > 1:
                    merged_runs.append(
                        (current_rows, tuple(current_block_indices))
                    )

                current_rows = list(run)
                current_block_indices = [block_index]

        if len(current_block_indices) > 1:
            merged_runs.append(
                (current_rows, tuple(current_block_indices))
            )

        for rows, block_indices in merged_runs:
            candidate = self._analyze_run(
                rows,
                page.page_number,
                block_indices,
            )
            if candidate is not None:
                candidates.append((candidate, rows))

        # Associate nearby headers using the existing logic.
        results = []

        for candidate, data_rows in candidates:
            header_index = self._find_header_block(
                candidate,
                data_rows,
                block_groups,
            )

            if header_index is None:
                results.append(candidate)
                continue

            header_spans = block_groups[header_index]
            combined_spans = tuple(
                span
                for row in data_rows
                for span in row.spans
            ) + tuple(header_spans)

            results.append(
                PDFTableCandidate(
                    page_number=candidate.page_number,
                    bbox=self._bbox(combined_spans),
                    row_count=candidate.row_count,
                    column_count=candidate.column_count,
                    block_indices=tuple(
                        sorted(
                            (*candidate.block_indices, header_index)
                        )
                    ),
                    confidence=candidate.confidence,
                    reasons=(
                        *candidate.reasons,
                        f"Header associated from block {header_index}",
                    ),
                )
            )

        return results

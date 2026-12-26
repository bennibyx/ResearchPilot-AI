"""Shared normalization and classification for PDF section metadata."""

import re

_NUMBERED_PREFIX = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+")

REFERENCE_SECTION_NAMES = frozenset(
    {"reference", "references", "bibliography", "works cited", "literature cited"}
)
EXCLUDED_DIMENSION_SECTION_NAMES = frozenset(
    {"related work", "acknowledgements", "acknowledgments"}
)


def normalize_section_title(section_title: str | None) -> str:
    """Normalize a section title and remove a leading numeric section label."""
    if not isinstance(section_title, str) or not section_title.strip():
        return ""

    normalized = " ".join(section_title.casefold().strip().split())
    normalized = _NUMBERED_PREFIX.sub("", normalized)
    return normalized.rstrip(" .:")


def is_reference_section(section_title: str | None) -> bool:
    """Return whether metadata identifies a bibliography section."""
    return normalize_section_title(section_title) in REFERENCE_SECTION_NAMES


def is_excluded_dimension_section(section_title: str | None) -> bool:
    """Return whether a section is unsuitable for dimension retrieval."""
    return normalize_section_title(section_title) in EXCLUDED_DIMENSION_SECTION_NAMES

"""Keyword-based passage retrieval using Okapi BM25."""

from collections import Counter
from collections.abc import Sequence
from math import isfinite, log
import re

from researchpilot.retrieval.vector_store import RetrievedChunk


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")


class BM25Retriever:
    """Rank stored research passages by lexical relevance."""

    def __init__(
        self,
        chunks: Sequence[RetrievedChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if (
            isinstance(k1, bool)
            or not isinstance(k1, (int, float))
            or not isfinite(k1)
            or k1 <= 0
        ):
            raise ValueError("k1 must be a finite positive number")

        if (
            isinstance(b, bool)
            or not isinstance(b, (int, float))
            or not isfinite(b)
            or not 0 <= b <= 1
        ):
            raise ValueError("b must be a finite number between 0 and 1")

        self.k1 = float(k1)
        self.b = float(b)
        self.chunks = tuple(chunks)

        chunk_ids = [chunk.chunk_id for chunk in self.chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Chunk IDs must be unique")

        self._tokens = tuple(
            self._tokenize(chunk.text) for chunk in self.chunks
        )
        self._term_frequencies = tuple(
            Counter(tokens) for tokens in self._tokens
        )

        self._document_frequencies: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            self._document_frequencies.update(frequencies.keys())

        self._document_count = len(self.chunks)
        self._document_lengths = tuple(
            len(tokens) for tokens in self._tokens
        )
        self._average_length = (
            sum(self._document_lengths) / self._document_count
            if self._document_count
            else 0.0
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase text and extract alphanumeric terms."""
        return _TOKEN_PATTERN.findall(text.lower())

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return relevant passages, optionally restricted to selected papers."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string")
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        selected_indices = list(range(len(self.chunks)))

        if document_ids is not None:
            if isinstance(document_ids, (str, bytes)) or not isinstance(
                document_ids, Sequence
            ):
                raise TypeError("document_ids must be a sequence of strings")
            if not document_ids:
                return []
            if any(not isinstance(item, str) for item in document_ids):
                raise TypeError("Every document ID must be a string")
            if any(not item.strip() for item in document_ids):
                raise ValueError("Document IDs cannot be empty")
            if len(document_ids) != len(set(document_ids)):
                raise ValueError("Document IDs must be unique")

            selected_ids = set(document_ids)
            selected_indices = [
                index
                for index, chunk in enumerate(self.chunks)
                if chunk.document_id in selected_ids
            ]

        if not selected_indices:
            return []

        selected_frequencies = [
            self._term_frequencies[index] for index in selected_indices
        ]
        selected_lengths = [
            self._document_lengths[index] for index in selected_indices
        ]

        document_count = len(selected_indices)
        document_frequencies: Counter[str] = Counter()
        for frequencies in selected_frequencies:
            document_frequencies.update(frequencies.keys())

        average_length = sum(selected_lengths) / document_count
        if average_length == 0:
            return []

        query_terms = self._tokenize(question)
        if not query_terms:
            return []

        scored: list[tuple[float, int, RetrievedChunk]] = []

        for index, frequencies, length in zip(
            selected_indices,
            selected_frequencies,
            selected_lengths,
            strict=True,
        ):
            score = 0.0

            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue

                document_frequency = document_frequencies[term]
                inverse_document_frequency = log(
                    1
                    + (
                        document_count
                        - document_frequency
                        + 0.5
                    )
                    / (document_frequency + 0.5)
                )

                length_normalizer = self.k1 * (
                    1 - self.b
                    + self.b * length / average_length
                )

                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + length_normalizer)
                )

            if score > 0:
                scored.append((score, index, self.chunks[index]))

        # Preserve original order when two passages have equal scores.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [chunk for _, _, chunk in scored[:top_k]]

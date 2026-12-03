from math import isfinite
from typing import Any, Protocol, Sequence


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingModel(Protocol):
    """Interface expected from an embedding model."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any:
        ...

    def get_sentence_embedding_dimension(self) -> int | None:
        ...


class EmbeddingService:
    """Generate validated text embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
        model: EmbeddingModel | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name must be a non-empty string")

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Batch size must be a positive integer")

        if type(normalize_embeddings) is not bool:
            raise TypeError("normalize_embeddings must be a boolean")

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    def _load_model(self) -> EmbeddingModel:
        """Load the model lazily when first required."""

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for one text."""

        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""

        if isinstance(texts, str):
            raise TypeError("Expected a sequence of texts, not one string")

        if not texts:
            return []

        validated_texts = list(texts)

        for index, text in enumerate(validated_texts):
            if not isinstance(text, str):
                raise TypeError(f"Text at index {index} must be a string")

            if not text.strip():
                raise ValueError(f"Text at index {index} cannot be empty")

        model = self._load_model()

        encoded = model.encode(
            validated_texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        raw_vectors = (
            encoded.tolist()
            if hasattr(encoded, "tolist")
            else encoded
        )

        if len(raw_vectors) != len(validated_texts):
            raise ValueError("Model returned an unexpected number of vectors")

        expected_dimension = model.get_sentence_embedding_dimension()
        vectors: list[list[float]] = []

        for index, raw_vector in enumerate(raw_vectors):
            vector = [float(value) for value in raw_vector]

            if not vector:
                raise ValueError(f"Embedding at index {index} is empty")

            if expected_dimension is not None:
                if len(vector) != expected_dimension:
                    raise ValueError(
                        f"Embedding at index {index} has an unexpected dimension"
                    )

            if not all(isfinite(value) for value in vector):
                raise ValueError(
                    f"Embedding at index {index} contains non-finite values"
                )

            vectors.append(vector)

        return vectors

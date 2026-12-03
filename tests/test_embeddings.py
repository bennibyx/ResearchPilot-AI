import pytest

from researchpilot.retrieval.embeddings import EmbeddingService


class FakeEmbeddingModel:
    """A predictable model for testing without downloads."""

    def encode(
        self,
        sentences,
        *,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
    ):
        return [[0.1, 0.2, 0.3] for _ in sentences]

    def get_sentence_embedding_dimension(self):
        return 3


def create_service():
    return EmbeddingService(model=FakeEmbeddingModel())


def test_embed_single_text():
    service = create_service()
    result = service.embed_text("Research paper")
    assert result == [0.1, 0.2, 0.3]


def test_embed_multiple_texts():
    service = create_service()
    result = service.embed_texts(["First paper", "Second paper"])
    assert len(result) == 2
    assert all(len(vector) == 3 for vector in result)


def test_empty_text_list_returns_empty_result():
    assert create_service().embed_texts([]) == []


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        create_service().embed_text("   ")


def test_non_string_text_is_rejected():
    with pytest.raises(TypeError):
        create_service().embed_texts(["Valid text", 123])


def test_string_is_not_accepted_as_text_sequence():
    with pytest.raises(TypeError):
        create_service().embed_texts("This is not a list")


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError):
        EmbeddingService(batch_size=0)


def test_invalid_model_name_is_rejected():
    with pytest.raises(ValueError):
        EmbeddingService(model_name="   ")


class InvalidDimensionModel(FakeEmbeddingModel):
    def encode(self, sentences, **kwargs):
        return [[0.1, 0.2] for _ in sentences]


def test_unexpected_embedding_dimension_is_rejected():
    service = EmbeddingService(model=InvalidDimensionModel())
    with pytest.raises(ValueError):
        service.embed_text("Research paper")


class InvalidValueModel(FakeEmbeddingModel):
    def encode(self, sentences, **kwargs):
        return [[float("nan"), 0.2, 0.3] for _ in sentences]


def test_non_finite_embedding_values_are_rejected():
    service = EmbeddingService(model=InvalidValueModel())
    with pytest.raises(ValueError):
        service.embed_text("Research paper")

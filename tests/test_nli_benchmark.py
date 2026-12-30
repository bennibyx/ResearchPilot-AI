import pytest
from pydantic import ValidationError

from researchpilot.evaluation.nli.benchmark import (
    NLIExample,
    NLIBenchmarkDataset,
)


def make_nli_example(example_id="nli-001"):
    return NLIExample(
        example_id=example_id,
        category="direct_support",
        document_title="Longformer: The Long-Document Transformer",
        evidence="We evaluate Longformer on WikiHop.",
        claim="Longformer was evaluated on WikiHop.",
        expected_label="entailment",
        difficulty="easy",
        source_type="controlled",
    )


def make_dataset(examples=None):
    return NLIBenchmarkDataset(
        dataset_id="researchpilot_nli_v1",
        version="1.0.0",
        description="Initial controlled NLI benchmark.",
        examples=(
            [make_nli_example()] if examples is None else examples
        ),
    )


def test_nli_example_accepts_valid_data():
    example = make_nli_example()

    assert example.example_id == "nli-001"
    assert example.expected_label == "entailment"


def test_nli_dataset_accepts_valid_examples():
    dataset = make_dataset([
        make_nli_example("nli-001"),
        make_nli_example("nli-002"),
    ])

    assert len(dataset.examples) == 2


def test_nli_dataset_rejects_duplicate_example_ids():
    with pytest.raises(ValidationError, match="must be unique"):
        make_dataset([
            make_nli_example("nli-001"),
            make_nli_example("nli-001"),
        ])


def test_nli_dataset_rejects_empty_examples():
    with pytest.raises(ValidationError):
        make_dataset([])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("category", "unknown_category"),
        ("expected_label", "supported"),
        ("difficulty", "very_easy"),
        ("source_type", "generated"),
    ],
)
def test_nli_example_rejects_invalid_fields(field, value):
    data = make_nli_example().model_dump()
    data[field] = value

    with pytest.raises(ValidationError):
        NLIExample(**data)


def test_nli_example_rejects_empty_evidence():
    data = make_nli_example().model_dump()
    data["evidence"] = ""

    with pytest.raises(ValidationError):
        NLIExample(**data)


def test_nli_example_rejects_extra_fields():
    data = make_nli_example().model_dump()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        NLIExample(**data)


def test_nli_example_is_immutable():
    example = make_nli_example()

    with pytest.raises(ValidationError):
        example.claim = "Modified claim."


def test_nli_dataset_json_round_trip():
    dataset = make_dataset()
    restored = NLIBenchmarkDataset.model_validate_json(
        dataset.model_dump_json()
    )

    assert restored == dataset


def test_nli_example_defaults_to_unreviewed():
    example = make_nli_example()
    assert example.review_status == "unreviewed"
    assert example.annotation_rationale is None


def test_nli_example_accepts_source_verified_metadata():
    data = make_nli_example().model_dump()
    data.update({
        "review_status": "source_verified",
        "annotation_rationale": "The evidence directly supports the claim.",
        "source_reference": "longformer.pdf, PDF page 5",
    })
    example = NLIExample(**data)
    assert example.review_status == "source_verified"


def test_nli_example_rejects_review_without_rationale():
    data = make_nli_example().model_dump()
    data.update({
        "review_status": "source_verified",
        "source_reference": "longformer.pdf, PDF page 5",
    })
    with pytest.raises(ValidationError, match="annotation rationale"):
        NLIExample(**data)


def test_nli_example_rejects_review_without_source_reference():
    data = make_nli_example().model_dump()
    data.update({
        "review_status": "source_verified",
        "annotation_rationale": "The evidence supports the claim.",
    })
    with pytest.raises(ValidationError, match="source reference"):
        NLIExample(**data)


from pathlib import Path


NLI_DATASET_DIR = Path("data/evaluation/nli")


@pytest.mark.parametrize(
    ("filename", "expected_version", "expected_count"),
    [
        ("researchpilot_nli_v1.json", "1.0.0", 8),
        ("researchpilot_nli_v2.json", "2.0.0", 14),
        ("researchpilot_nli_v3.json", "3.0.0", 14),
    ],
)
def test_nli_benchmark_files_load_with_backward_compatibility(
    filename, expected_version, expected_count
):
    dataset = NLIBenchmarkDataset.model_validate_json(
        (NLI_DATASET_DIR / filename).read_text(encoding="utf-8")
    )

    assert dataset.version == expected_version
    assert len(dataset.examples) == expected_count


def test_nli_v3_review_status_distribution():
    dataset = NLIBenchmarkDataset.model_validate_json(
        (NLI_DATASET_DIR / "researchpilot_nli_v3.json").read_text(
            encoding="utf-8"
        )
    )

    statuses = {
        example.example_id: example.review_status
        for example in dataset.examples
    }

    assert len(statuses) == 14
    assert sum(status == "source_verified" for status in statuses.values()) == 2
    assert sum(status == "unreviewed" for status in statuses.values()) == 12
    assert statuses["nli-008"] == "source_verified"
    assert statuses["nli-012"] == "source_verified"


@pytest.mark.parametrize(
    "filename",
    ["researchpilot_nli_v1.json", "researchpilot_nli_v2.json"],
)
def test_legacy_nli_datasets_default_to_unreviewed(filename):
    dataset = NLIBenchmarkDataset.model_validate_json(
        (NLI_DATASET_DIR / filename).read_text(encoding="utf-8")
    )

    assert all(
        example.review_status == "unreviewed"
        for example in dataset.examples
    )


def test_nli_v4_contains_19_source_verified_examples():
    dataset = NLIBenchmarkDataset.model_validate_json(
        (NLI_DATASET_DIR / "researchpilot_nli_v4.json").read_text(
            encoding="utf-8"
        )
    )

    assert dataset.version == "4.0.0"
    assert len(dataset.examples) == 19

    example_ids = [example.example_id for example in dataset.examples]
    assert len(set(example_ids)) == 19

    assert all(
        example.review_status == "source_verified"
        for example in dataset.examples
    )

    assert all(
        example.annotation_rationale
        and example.annotation_rationale.strip()
        and example.source_reference
        and example.source_reference.strip()
        for example in dataset.examples
    )


def test_nli_v4_splits_compound_comparison_into_atomic_examples():
    dataset = NLIBenchmarkDataset.model_validate_json(
        (NLI_DATASET_DIR / "researchpilot_nli_v4.json").read_text(
            encoding="utf-8"
        )
    )

    examples = {
        example.example_id: example
        for example in dataset.examples
    }

    expected_ids = {
        "nli-002a",
        "nli-002b",
        "nli-002c",
        "nli-002d",
        "nli-002e",
        "nli-002f",
    }

    assert expected_ids.issubset(examples)

    for example_id in expected_ids:
        assert examples[example_id].expected_label == "entailment"
        assert examples[example_id].review_status == "source_verified"

    assert "nli-002" not in examples

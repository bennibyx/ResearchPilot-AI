"""Tests for semantic verification report persistence."""

import json

import pytest
from pydantic import ValidationError

from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationReport,
)
from researchpilot.research.semantic_verification_io import (
    load_semantic_verification_report,
    save_semantic_verification_report,
)


def make_report():
    verification = SemanticVerification(
        observation_index=1,
        dimension="methodology",
        observation_text="The paper describes its research approach.",
        evidence_ids=["E1"],
        outcome="supported",
        explanation="The cited passage supports the observation.",
        supported_aspects=["The research approach is described."],
        unsupported_aspects=[],
    )

    return SemanticVerificationReport(
        comparison_document_ids=["paper-1", "paper-2"],
        provider="ollama",
        model="qwen3:1.7b",
        verifications=[verification],
    )


def test_save_report_creates_valid_json(tmp_path):
    path = tmp_path / "reports" / "semantic.json"
    report = make_report()

    saved_path = save_semantic_verification_report(path, report)

    assert saved_path == path
    assert path.is_file()

    saved_data = json.loads(path.read_text(encoding="utf-8"))

    assert saved_data["comparison_document_ids"] == [
        "paper-1",
        "paper-2",
    ]
    assert saved_data["provider"] == "ollama"
    assert saved_data["model"] == "qwen3:1.7b"
    assert saved_data["verifications"][0]["evidence_ids"] == ["E1"]


def test_load_report_restores_valid_report(tmp_path):
    path = tmp_path / "semantic.json"
    report = make_report()

    path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    loaded = load_semantic_verification_report(path)

    assert loaded == report
    assert loaded.verifications[0].outcome == "supported"


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "semantic.json"
    original = make_report()

    save_semantic_verification_report(path, original)
    loaded = load_semantic_verification_report(path)

    assert loaded.model_dump(mode="json") == (
        original.model_dump(mode="json")
    )


def test_load_missing_report_raises_error(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_semantic_verification_report(path)


def test_load_malformed_json_raises_error(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_semantic_verification_report(path)


def test_load_invalid_report_schema_raises_error(tmp_path):
    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps({
            "comparison_document_ids": ["paper-1"],
            "provider": "ollama",
            "model": "qwen3:1.7b",
            "verifications": [],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_semantic_verification_report(path)


def test_save_refuses_to_overwrite_existing_report(tmp_path):
    path = tmp_path / "semantic.json"
    path.write_text("original content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_semantic_verification_report(path, make_report())

    assert path.read_text(encoding="utf-8") == "original content"


def test_save_rejects_wrong_report_type(tmp_path):
    path = tmp_path / "semantic.json"

    with pytest.raises(TypeError, match="SemanticVerificationReport"):
        save_semantic_verification_report(path, {"verifications": []})


def test_load_rejects_extra_fields(tmp_path):
    path = tmp_path / "extra.json"
    data = make_report().model_dump(mode="json")
    data["unexpected_field"] = "not allowed"

    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_semantic_verification_report(path)

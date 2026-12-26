from researchpilot.research.ollama_provider import (
    _numeric_retry_guidance,
)


def test_numeric_retry_guidance_includes_rejected_values():
    error = (
        "Observation in dimension 'methodology' contains numerical "
        "values absent from its cited evidence: ['64']"
    )

    guidance = _numeric_retry_guidance(error)

    assert "['64']" in guidance
    assert "Remove every unsupported numerical value" in guidance
    assert "Do not replace a rejected number with another number" in guidance
    assert "ALL supplied evidence passages" in guidance
    assert "replace the incorrect citation" in guidance
    assert "support the entire claim" in guidance


def test_numeric_retry_guidance_is_empty_for_other_errors():
    guidance = _numeric_retry_guidance(
        "Observation contains invalid citation provenance"
    )

    assert guidance == ""


def test_numeric_retry_guidance_preserves_full_validation_error():
    error = (
        "Observation in dimension 'results' contains numerical "
        "values absent from its cited evidence: ['12.5', '90%']"
    )

    guidance = _numeric_retry_guidance(error)

    assert error in guidance

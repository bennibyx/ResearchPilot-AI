"""Tests for the Ollama paper comparison provider."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.research.models import (
    ExtractionRejection,
    PaperComparisonDraft,
)
from researchpilot.research.ollama_provider import (
    COMPARISON_SYSTEM_INSTRUCTIONS,
    OllamaPaperComparisonProvider,
    PaperComparisonLLMResponse,
    PaperExtractionResult,
    _normalize_dimension_aliases,
    _numeric_tokens,
)


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        if not self.responses:
            raise AssertionError("Unexpected extra model request")

        content = self.responses.pop(0)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content)
                )
            ]
        )


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(
            completions=self.completions
        )


def make_context():
    evidence = [
        EvidenceItem(
            evidence_id="E1",
            document_id="paper-a",
            chunk_id="chunk-a",
            document_name="paper-a.pdf",
            page_number=2,
            section_title="Methodology",
            text="Paper A uses an attention mechanism.",
            start_char=0,
            end_char=40,
        ),
        EvidenceItem(
            evidence_id="E2",
            document_id="paper-b",
            chunk_id="chunk-b",
            document_name="paper-b.pdf",
            page_number=4,
            section_title="Methodology",
            text="Paper B uses an attention mechanism.",
            start_char=0,
            end_char=40,
        ),
    ]

    return AssembledContext(
        question="Compare the methodologies.",
        evidence=evidence,
        context_text="[E1] Paper A\n[E2] Paper B",
        excluded_chunk_ids=[],
        context_char_count=30,
    )


def make_draft():
    """Build a valid response in the LLM-facing schema."""
    return PaperComparisonLLMResponse(
        observations=[],
        insufficient_evidence_dimensions=[
            "research_objective",
            "methodology",
            "dataset",
            "experimental_setup",
            "evaluation_metric",
            "results",
            "limitations",
        ],
    )


def make_invalid_overlapping_json():
    return (
        '{"document_ids":["paper-a","paper-b"],'
        '"observations":[{'
        '"dimension":"results",'
        '"observation":"An unsupported result.",'
        '"observation_type":"reported_fact",'
        '"comparison_scope":"single_paper",'
        '"citations":[{"evidence_id":"E1"}]'
        '}],'
        '"insufficient_evidence_dimensions":["results"]}'
    )



def make_invalid_numeric_json():
    return (
        '{"observations":[{'
        '"dimension":"dataset",'
        '"observation":"The datasets include CoNLL-2012 and CoNLL-2013.",'
        '"observation_type":"reported_fact",'
        '"comparison_scope":"single_paper",'
        '"citations":[{"evidence_id":"E1"}]'
        '}],'
        '"insufficient_evidence_dimensions":[]}'
    )

def make_client(*responses):
    return FakeClient(list(responses))


def make_provider(client=None):
    return OllamaPaperComparisonProvider(
        client=client or make_client(
            make_draft().model_dump_json(),
            make_draft().model_dump_json(),
        ),
        model="qwen3:1.7b",
    )

def test_provider_initialization():
    provider = make_provider()
    assert provider.model == "qwen3:1.7b"


def test_provider_rejects_missing_client():
    with pytest.raises(ValueError, match="client"):
        OllamaPaperComparisonProvider(
            client=None,
            model="qwen3:1.7b",
        )


def test_provider_rejects_empty_model():
    with pytest.raises(ValueError, match="model"):
        OllamaPaperComparisonProvider(
            client=make_client(make_draft().model_dump_json()),
            model=" ",
        )


def test_provider_generates_structured_comparison():
    client = make_client(
        make_draft().model_dump_json(),
        make_draft().model_dump_json(),
    )
    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert isinstance(result, PaperComparisonDraft)
    assert result.document_ids == ["paper-a", "paper-b"]
    assert set(result.insufficient_evidence_dimensions) == {
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    }
    assert len(client.completions.calls) == 2
    call = client.completions.calls[0]
    assert call["model"] == "qwen3:1.7b"
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["schema"] == (
        PaperComparisonLLMResponse.model_json_schema()
    )

def test_provider_rejects_invalid_document_selection():
    provider = make_provider()

    with pytest.raises(ValueError, match="At least two"):
        provider.generate(make_context(), ["paper-a"])


def test_provider_marks_omitted_dimensions_insufficient():
    response_a = PaperComparisonLLMResponse(
        observations=[
            {
                "dimension": "methodology",
                "observation": "Paper A uses an attention mechanism.",
                "observation_type": "reported_fact",
                "comparison_scope": "single_paper",
                "citations": [{"evidence_id": "E1"}],
            }
        ],
        insufficient_evidence_dimensions=[],
    )
    response_b = PaperComparisonLLMResponse(
        observations=[
            {
                "dimension": "methodology",
                "observation": "Paper B uses an attention mechanism.",
                "observation_type": "reported_fact",
                "comparison_scope": "single_paper",
                "citations": [{"evidence_id": "E2"}],
            }
        ],
        insufficient_evidence_dimensions=[],
    )
    client = make_client(
        response_a.model_dump_json(),
        response_b.model_dump_json(),
    )
    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    methodology = [
        item for item in result.observations
        if item.dimension == "methodology"
    ]
    assert len(methodology) == 2
    assert [item.comparison_scope for item in methodology] == [
        "single_paper",
        "single_paper",
    ]
    assert all(
        "Side by side:" not in item.observation
        for item in methodology
    )
    assert set(result.insufficient_evidence_dimensions) == {
        "research_objective",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    }
    assert len(client.completions.calls) == 2

def test_provider_rejects_unselected_paper_evidence():
    provider = make_provider()

    with pytest.raises(ValueError, match="unselected papers"):
        provider.generate(make_context(), ["paper-a", "paper-c"])


def test_provider_rejects_evidence_from_one_paper():
    context = make_context().model_copy(
        update={"evidence": [make_context().evidence[0]]}
    )

    with pytest.raises(ValueError, match="at least two papers"):
        make_provider().generate(context, ["paper-a", "paper-b"])


def test_provider_returns_insufficient_evidence_without_model_call():
    client = make_client(make_draft().model_dump_json())
    provider = make_provider(client)

    context = AssembledContext(
        question="Compare the papers.",
        evidence=[],
        context_text="",
        excluded_chunk_ids=[],
        context_char_count=0,
    )

    result = provider.generate(context, ["paper-a", "paper-b"])

    assert result.observations == []
    assert "results" in result.insufficient_evidence_dimensions
    assert client.completions.calls == []


def test_provider_retries_empty_response_then_rejects_second_empty():
    client = make_client(None, None)
    with pytest.raises(
        ValueError,
        match="Paper extraction for.*failed after one correction attempt",
    ):
        make_provider(client).generate(
            make_context(),
            ["paper-a", "paper-b"],
        )

    assert len(client.completions.calls) == 2
    assert "previous response failed validation" in (
        client.completions.calls[1]["messages"][-1]["content"]
    )

def test_provider_retries_invalid_json_and_accepts_corrected_response():
    invalid = make_invalid_overlapping_json()
    valid = make_draft().model_dump_json()
    client = make_client(invalid, valid, valid)

    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert isinstance(result, PaperComparisonDraft)
    assert len(client.completions.calls) == 3
    correction_messages = client.completions.calls[1]["messages"]
    assert any(
        "Validation error:" in str(message.get("content", ""))
        for message in correction_messages
    )

    correction_text = "\\n".join(
        str(message.get("content", ""))
        for message in correction_messages
    )
    assert "IMPORTANT CORRECTION RULES" in correction_text
    assert "Conflicting dimensions: results." in correction_text
    assert "Re-examine the supplied evidence" in correction_text
    assert "directly supported" in correction_text
    assert "remove that dimension from insufficient_evidence_dimensions" in (
        correction_text
    )


def test_provider_retries_unsupported_numeric_claim():
    invalid = make_invalid_numeric_json()
    valid = make_draft().model_dump_json()
    client = make_client(invalid, valid, valid)

    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert isinstance(result, PaperComparisonDraft)
    assert len(client.completions.calls) == 3

    retry_messages = client.completions.calls[1]["messages"]
    correction_text = "\\n".join(
        str(message.get("content", ""))
        for message in retry_messages
    )

    assert "2012" in correction_text
    assert "2013" in correction_text
    assert "NUMERICAL VALIDATION FAILURE" in correction_text
    assert "Remove every unsupported numerical value" in correction_text
    assert "ALL supplied evidence passages" in correction_text
    assert "directly supports the complete claim" in correction_text
    assert "passages actually cited" in correction_text


def test_provider_retry_can_correct_numeric_evidence_citation():
    def make_response(evidence_id):
        return (
            '{"observations":[{'
            '"dimension":"dataset",'
            '"observation":"The experiments use the WMT14 dataset '
            'with an 80% training split.",'
            '"observation_type":"reported_fact",'
            '"comparison_scope":"single_paper",'
            f'"citations":[{{"evidence_id":"{evidence_id}"}}]'
            '}],'
            '"insufficient_evidence_dimensions":[]}'
        )

    context = AssembledContext(
        question="Identify the dataset and training split.",
        evidence=[
            EvidenceItem(
                evidence_id="E1",
                document_id="paper-a",
                chunk_id="chunk-a",
                document_name="paper-a.pdf",
                page_number=2,
                section_title="Introduction",
                text="The paper introduces an attention-based architecture.",
                start_char=0,
                end_char=60,
            ),
            EvidenceItem(
                evidence_id="E2",
                document_id="paper-a",
                chunk_id="chunk-b",
                document_name="paper-a.pdf",
                page_number=5,
                section_title="Experimental Setup",
                text=(
                    "The experiments use the WMT14 dataset "
                    "with an 80% training split."
                ),
                start_char=0,
                end_char=75,
            ),
        ],
        context_text="[E1] Introduction\n[E2] Experimental Setup",
        excluded_chunk_ids=[],
        context_char_count=70,
    )

    client = make_client(
        make_response("E1"),
        make_response("E2"),
    )

    provider = make_provider(client)

    result = provider._extract_one_paper(
        context,
        "paper-a",
        {
            "E1": "paper-a",
            "E2": "paper-a",
        },
    )

    assert len(client.completions.calls) == 2
    assert isinstance(result.response, PaperComparisonLLMResponse)
    assert len(result.response.observations) == 1
    assert result.response.observations[0].citations[0].evidence_id == "E2"
    assert result.numeric_rejections == []

    initial_prompt = "\\n".join(
        str(message.get("content", ""))
        for message in client.completions.calls[0]["messages"]
    )
    assert "WMT14 dataset" in initial_prompt
    assert "80% training split" in initial_prompt

    retry_prompt = "\\n".join(
        str(message.get("content", ""))
        for message in client.completions.calls[1]["messages"]
    )
    assert "NUMERICAL VALIDATION FAILURE" in retry_prompt
    assert "ALL supplied evidence passages" in retry_prompt


def test_provider_retains_valid_observations_and_audits_numeric_rejections():
    def make_response(observations):
        import json

        return json.dumps({
            "observations": observations,
            "insufficient_evidence_dimensions": [],
        })

    valid_observation = {
        "dimension": "dataset",
        "observation": "The experiments use the English dataset.",
        "observation_type": "reported_fact",
        "comparison_scope": "single_paper",
        "citations": [{"evidence_id": "E1"}],
    }

    invalid_observation = {
        "dimension": "dataset",
        "observation": "The experiments use 64 GPUs.",
        "observation_type": "reported_fact",
        "comparison_scope": "single_paper",
        "citations": [{"evidence_id": "E1"}],
    }

    context = AssembledContext(
        question="Identify the dataset and experimental setup.",
        evidence=[
            EvidenceItem(
                evidence_id="E1",
                document_id="paper-a",
                chunk_id="chunk-a",
                document_name="paper-a.pdf",
                page_number=3,
                section_title="Experimental Setup",
                text="The experiments use the English dataset.",
                start_char=0,
                end_char=42,
            ),
        ],
        context_text="[E1] The experiments use the English dataset.",
        excluded_chunk_ids=[],
        context_char_count=45,
    )

    first_response = make_response([invalid_observation])
    second_response = make_response([
        valid_observation,
        invalid_observation,
    ])

    client = make_client(first_response, second_response)
    result = make_provider(client)._extract_one_paper(
        context,
        "paper-a",
        {"E1": "paper-a"},
    )

    assert len(client.completions.calls) == 2

    # The valid observation is preserved unchanged.
    assert len(result.response.observations) == 1
    accepted = result.response.observations[0]
    assert accepted.observation == valid_observation["observation"]
    assert accepted.dimension == "dataset"

    # The rejected observation is preserved in the audit diagnostics.
    assert len(result.numeric_rejections) == 1
    rejected = result.numeric_rejections[0]
    assert rejected.document_id == "paper-a"
    assert rejected.dimension == "dataset"
    assert rejected.observation == invalid_observation["observation"]
    assert rejected.evidence_ids == ["E1"]
    assert rejected.unsupported_numeric_values == ["64"]
    assert "absent from its cited evidence" in rejected.reason

    # A valid observation remains sufficient for its dimension.
    assert "dataset" not in result.response.insufficient_evidence_dimensions


def test_provider_records_repeated_unsupported_numeric_claim():
    invalid = make_invalid_numeric_json()
    valid = make_draft().model_dump_json()
    client = make_client(invalid, invalid, valid)

    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert isinstance(result, PaperComparisonDraft)
    assert len(client.completions.calls) == 3

    # The unsupported paper-a observation is rejected, not silently accepted.
    assert not [
        item for item in result.observations
        if item.dimension == "dataset"
        and item.citations[0].evidence_id == "E1"
    ]

    assert len(result.numeric_rejections) == 1
    rejection = result.numeric_rejections[0]
    assert rejection.document_id == "paper-a"
    assert rejection.dimension == "dataset"
    assert rejection.unsupported_numeric_values == ["2012", "2013"]
    assert rejection.evidence_ids == ["E1"]

def test_provider_rejects_invalid_response_after_one_retry():
    invalid = make_invalid_overlapping_json()
    client = make_client(invalid, invalid)

    with pytest.raises(
        ValueError,
        match="after one correction attempt",
    ):
        make_provider(client).generate(
            make_context(),
            ["paper-a", "paper-b"],
        )

    assert len(client.completions.calls) == 2


def test_comparison_instructions_define_single_paper_extraction_rules():
    assert "single_paper" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "ONE research paper" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "cross_paper" not in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "observations" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "insufficient_evidence_dimensions" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "Never use generic scientific assumptions" in (
        COMPARISON_SYSTEM_INSTRUCTIONS
    )
    assert "counterpart" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "current paper only" in COMPARISON_SYSTEM_INSTRUCTIONS
    assert "explicitly acknowledged by the current paper's" in (
        COMPARISON_SYSTEM_INSTRUCTIONS
    )
    normalized_instructions = " ".join(
        COMPARISON_SYSTEM_INSTRUCTIONS.split()
    )
    assert "Missing retrieved information is not an author-reported limitation" in (
        normalized_instructions
    )
    assert "Every observation MUST express one independently testable" in (
        normalized_instructions
    )
    assert "Atomicity is mandatory, not optional" in normalized_instructions
    assert "create separate observations for those facts" in normalized_instructions
    assert "independent evidence verification" in normalized_instructions
    assert "Every citation must support the complete observation" in (
        normalized_instructions
    )

@pytest.mark.parametrize(
    ("model_value", "expected_value"),
    [
        ("research_objectives", "research_objective"),
        ("methodologies", "methodology"),
        ("datasets", "dataset"),
        ("experimental_setups", "experimental_setup"),
        ("evaluation_metrics", "evaluation_metric"),
    ],
)
def test_normalizes_plural_dimension_aliases(
    model_value,
    expected_value,
):
    payload = {
        "observations": [{"dimension": model_value}],
    }

    result = _normalize_dimension_aliases(payload)

    assert result["observations"][0]["dimension"] == expected_value


def test_normalizes_insufficient_evidence_dimension_aliases():
    payload = {
        "insufficient_evidence_dimensions": [
            "research_objectives",
            "methodologies",
            "datasets",
            "experimental_setups",
            "evaluation_metrics",
        ],
    }

    result = _normalize_dimension_aliases(payload)

    assert result["insufficient_evidence_dimensions"] == [
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
    ]


def test_normalization_preserves_valid_singular_dimensions():
    payload = {
        "observations": [{"dimension": "methodology"}],
        "insufficient_evidence_dimensions": ["dataset"],
    }

    result = _normalize_dimension_aliases(payload)

    assert result == payload


def test_unknown_dimension_is_not_silently_normalized():
    payload = {
        "observations": [{"dimension": "unknown_dimension"}],
    }

    result = _normalize_dimension_aliases(payload)

    assert result["observations"][0]["dimension"] == "unknown_dimension"


def test_unknown_dimension_is_still_rejected_by_schema():
    payload = {
        "document_ids": ["paper-a", "paper-b"],
        "observations": [
            {
                "dimension": "unknown_dimension",
                "observation": "A test observation.",
                "observation_type": "reported_fact",
                "comparison_scope": "single_paper",
                "citations": [{"evidence_id": "E1"}],
            }
        ],
        "insufficient_evidence_dimensions": [],
    }

    normalized = _normalize_dimension_aliases(payload)

    with pytest.raises(Exception):
        PaperComparisonDraft.model_validate(normalized)



def test_provider_rejects_model_generated_ids_and_uses_trusted_ids():
    response = make_draft().model_dump()
    response["document_ids"] = ["incorrect-paper-a", "incorrect-paper-b"]

    import json

    client = make_client(
        json.dumps(response),
        make_draft().model_dump_json(),
        make_draft().model_dump_json(),
    )
    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert result.document_ids == ["paper-a", "paper-b"]
    assert len(client.completions.calls) == 3

def test_llm_response_schema_does_not_require_document_ids():
    schema = PaperComparisonLLMResponse.model_json_schema()

    assert "document_ids" not in schema["properties"]
    assert "document_ids" not in schema.get("required", [])
    assert set(schema["required"]) == {
        "observations",
        "insufficient_evidence_dimensions",
    }



def test_llm_response_accepts_empty_comparison():
    result = PaperComparisonLLMResponse(
        observations=[],
        insufficient_evidence_dimensions=[],
    )

    assert result.observations == []
    assert result.insufficient_evidence_dimensions == []


def test_llm_response_rejects_observed_and_insufficient_dimension():
    with pytest.raises(
        ValidationError,
        match="cannot contain observations",
    ):
        PaperComparisonLLMResponse(
            observations=[
                {
                    "dimension": "research_objective",
                    "observation": "The paper studies long-range context.",
                    "observation_type": "inferred_observation",
                    "comparison_scope": "single_paper",
                    "citations": [{"evidence_id": "E1"}],
                }
            ],
            insufficient_evidence_dimensions=[
                "research_objective",
                "methodology",
            ],
        )


def test_llm_response_accepts_all_dimensions_as_insufficient():
    dimensions = [
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    ]

    result = PaperComparisonLLMResponse(
        observations=[],
        insufficient_evidence_dimensions=dimensions,
    )

    assert set(result.insufficient_evidence_dimensions) == set(dimensions)


def test_llm_response_accepts_partial_dimension_coverage():
    result = PaperComparisonLLMResponse(
        observations=[],
        insufficient_evidence_dimensions=[
            "research_objective",
            "methodology",
            "dataset",
            "experimental_setup",
            "evaluation_metric",
            "results",
        ],
    )

    assert "limitations" not in result.insufficient_evidence_dimensions


def test_llm_response_accepts_multiple_observations_for_same_dimension():
    payload = make_draft().model_dump()

    payload["insufficient_evidence_dimensions"].remove("methodology")

    payload["observations"] = [
        {
            "dimension": "methodology",
            "observation": "The first paper-specific methodology fact.",
            "observation_type": "reported_fact",
            "comparison_scope": "single_paper",
            "citations": [{"evidence_id": "E1"}],
        },
        {
            "dimension": "methodology",
            "observation": "A second distinct methodology fact.",
            "observation_type": "reported_fact",
            "comparison_scope": "single_paper",
            "citations": [{"evidence_id": "E2"}],
        },
    ]

    result = PaperComparisonLLMResponse.model_validate(payload)

    observed_dimensions = [
        item.dimension for item in result.observations
    ]
    assert observed_dimensions.count("methodology") == 2


def test_provider_retries_incorrect_cross_paper_provenance():
    required_dimensions = [
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    ]

    def response_with_scope(scope, evidence_id, observation):
        return PaperComparisonLLMResponse(
            observations=[
                {
                    "dimension": "methodology",
                    "observation": observation,
                    "observation_type": "reported_fact",
                    "comparison_scope": scope,
                    "citations": [{"evidence_id": evidence_id}],
                }
            ],
            insufficient_evidence_dimensions=[
                dimension
                for dimension in required_dimensions
                if dimension != "methodology"
            ],
        ).model_dump_json()

    client = make_client(
        response_with_scope(
            "cross_paper", "E1",
            "Paper A uses an attention mechanism.",
        ),
        response_with_scope(
            "single_paper", "E1",
            "Paper A uses an attention mechanism.",
        ),
        response_with_scope(
            "single_paper", "E2",
            "Paper B uses an attention mechanism.",
        ),
    )

    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert len(client.completions.calls) == 3
    methodology = [
        item for item in result.observations
        if item.dimension == "methodology"
    ]
    assert [item.comparison_scope for item in methodology] == [
        "single_paper",
        "single_paper",
    ]
    assert all(
        item.comparison_scope != "cross_paper"
        for item in methodology
    )
    correction = client.completions.calls[1]["messages"][-1]["content"]
    assert "cross_paper" in correction
    assert "paper-a" in correction
    assert "Paper extraction must use single_paper scope" in correction



def test_global_coverage_requires_evidence_from_every_selected_paper():
    response_a = PaperComparisonLLMResponse(
        observations=[
            {
                "dimension": "methodology",
                "observation": "Paper A uses an attention mechanism.",
                "observation_type": "reported_fact",
                "comparison_scope": "single_paper",
                "citations": [{"evidence_id": "E1"}],
            }
        ],
        insufficient_evidence_dimensions=[],
    )
    response_b = PaperComparisonLLMResponse(
        observations=[],
        insufficient_evidence_dimensions=[
            "research_objective",
            "methodology",
            "dataset",
            "experimental_setup",
            "evaluation_metric",
            "results",
            "limitations",
        ],
    )

    client = make_client(
        response_a.model_dump_json(),
        response_b.model_dump_json(),
    )
    result = make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert "methodology" not in result.insufficient_evidence_dimensions
    assert "methodology" in result.incompletely_covered_dimensions
    assert "methodology" not in (
        result.paper_coverage[0].insufficient_evidence_dimensions
    )
    assert "methodology" in (
        result.paper_coverage[1].insufficient_evidence_dimensions
    )


def test_guided_generation_includes_dimension_evidence_in_each_paper_prompt():
    client = make_client(
        make_draft().model_dump_json(),
        make_draft().model_dump_json(),
    )
    provider = make_provider(client)

    guidance = {
        "paper-a": {
            "research_objective": ["E1"],
            "methodology": ["E1"],
            "dataset": [],
            "experimental_setup": [],
            "evaluation_metric": [],
            "results": [],
            "limitations": [],
        },
        "paper-b": {
            "research_objective": [],
            "methodology": ["E2"],
            "dataset": ["E2"],
            "experimental_setup": [],
            "evaluation_metric": [],
            "results": [],
            "limitations": [],
        },
    }

    provider.generate_with_retrieval_guidance(
        make_context(),
        ["paper-a", "paper-b"],
        guidance,
    )

    assert len(client.completions.calls) == 2

    prompt_a = client.completions.calls[0]["messages"][-1]["content"]
    prompt_b = client.completions.calls[1]["messages"][-1]["content"]

    guidance_a = prompt_a.split(
        "DIMENSION-SPECIFIC RETRIEVAL GUIDANCE:", 1
    )[1].split("Evidence from this paper only:", 1)[0]

    assert "\nresearch_objective: E1" in guidance_a
    assert "\nmethodology: E1" in guidance_a
    assert r"\n" not in guidance_a

    assert "research_objective: E1" in prompt_a
    assert "methodology: E1" in prompt_a
    assert "dataset: No selected retrieval matches" in prompt_a
    assert "research_objective: No selected retrieval matches" in prompt_b
    assert "methodology: E2" in prompt_b
    assert "dataset: E2" in prompt_b

    assert "These IDs are retrieval relevance hints, not proof." in prompt_a
    assert "These IDs are retrieval relevance hints, not proof." in prompt_b

    assert "Paper A uses an attention mechanism." in prompt_a
    assert "Paper B uses an attention mechanism." not in prompt_a
    assert "Paper B uses an attention mechanism." in prompt_b
    assert "Paper A uses an attention mechanism." not in prompt_b


def test_provider_retry_does_not_replay_invalid_assistant_response():
    invalid = make_invalid_overlapping_json()
    valid = make_draft().model_dump_json()

    client = make_client(invalid, valid, valid)

    make_provider(client).generate(
        make_context(),
        ["paper-a", "paper-b"],
    )

    first_request = client.completions.calls[0]["messages"]
    retry_request = client.completions.calls[1]["messages"]

    assert retry_request[0] == first_request[0]
    assert retry_request[1] == first_request[1]

    assert not any(
        message["role"] == "assistant"
        and message.get("content") == invalid
        for message in retry_request
    )

    correction_text = "\\n".join(
        message.get("content", "")
        for message in retry_request
        if message["role"] == "user"
    )

    assert "IMPORTANT CORRECTION RULES" in correction_text
    assert "Valid evidence IDs for this paper: E1" in correction_text
    assert "Valid evidence IDs for this paper: E2" not in correction_text



def _extract_with_retry_payload(payload):
    serialized = json.dumps(payload)
    client = make_client(serialized, serialized)
    provider = make_provider(client)

    result = provider._extract_one_paper(
        make_context(),
        "paper-a",
        {"E1": "paper-a"},
    )
    assert len(client.completions.calls) == 2
    return result


def _observation(dimension, text):
    return {
        "dimension": dimension,
        "observation": text,
        "observation_type": "reported_fact",
        "comparison_scope": "single_paper",
        "citations": [{"evidence_id": "E1"}],
    }


def test_final_retry_rejects_conflicting_dimension_observation():
    payload = {
        "observations": [
            _observation("results", "An unsupported result.")
        ],
        "insufficient_evidence_dimensions": ["results"],
    }

    result = _extract_with_retry_payload(payload)

    assert result.response.observations == []
    assert "results" in result.response.insufficient_evidence_dimensions
    assert len(result.extraction_rejections) == 1
    assert result.extraction_rejections[0].dimension == "results"
    assert "also marked as having insufficient evidence" in (
        result.extraction_rejections[0].reason
    )


def test_final_retry_rejects_placeholder_observation():
    payload = {
        "observations": [
            _observation(
                "methodology",
                "The paper uses [specific methodology].",
            )
        ],
        "insufficient_evidence_dimensions": [],
    }

    result = _extract_with_retry_payload(payload)

    assert result.response.observations == []
    assert "methodology" in result.response.insufficient_evidence_dimensions
    assert len(result.extraction_rejections) == 1
    assert result.extraction_rejections[0].dimension == "methodology"
    assert result.extraction_rejections[0].document_id == "paper-a"
    assert result.extraction_rejections[0].evidence_ids == ["E1"]
    assert "Placeholder text" in result.extraction_rejections[0].reason


def test_final_retry_preserves_valid_observation_beside_placeholder():
    payload = {
        "observations": [
            _observation(
                "methodology",
                "Paper A uses an attention mechanism.",
            ),
            _observation(
                "methodology",
                "The paper uses [specific methodology].",
            ),
        ],
        "insufficient_evidence_dimensions": [],
    }

    result = _extract_with_retry_payload(payload)

    assert len(result.response.observations) == 1
    assert (
        result.response.observations[0].observation
        == "Paper A uses an attention mechanism."
    )
    assert "methodology" not in result.response.insufficient_evidence_dimensions
    assert len(result.extraction_rejections) == 1
    assert result.extraction_rejections[0].dimension == "methodology"


def test_numeric_tokens_excludes_bleu_metric_identifier():
    assert _numeric_tokens("BLEU-4 and perplexity") == set()


def test_numeric_tokens_preserves_actual_numeric_claims():
    assert _numeric_tokens("15% improvement across 150,000 examples on 8 GPUs") == {"15%", "150000", "8"}


def _make_experiment_scope_response():
    return PaperComparisonLLMResponse.model_validate(
        {
            "observations": [
                {
                    "dimension": "experimental_setup",
                    "observation": (
                        "The model used 32GB V100 GPUs and "
                        "was trained for 150K steps."
                    ),
                    "observation_type": "reported_fact",
                    "comparison_scope": "single_paper",
                    "citations": [
                        {"evidence_id": "E4"},
                        {"evidence_id": "E12"},
                    ],
                }
            ],
            "insufficient_evidence_dimensions": [],
        }
    )


def test_experimental_context_validator_rejects_mixed_model_scales():
    from researchpilot.research.ollama_provider import (
        _validate_experimental_context_consistency,
    )

    response = _make_experiment_scope_response()
    evidence = {
        "E4": (
            "The Longformer-large model was trained using "
            "32GB V100 GPUs."
        ),
        "E12": (
            "Each configuration was trained for 150K steps "
            "with a small model on text8."
        ),
    }

    with pytest.raises(ValueError, match="Potential cross-experiment merge"):
        _validate_experimental_context_consistency(response, evidence)


def test_experimental_context_filter_marks_mixed_dimension_insufficient():
    from researchpilot.research.ollama_provider import (
        _filter_experimental_context_observations,
    )

    response = _make_experiment_scope_response()
    evidence = {
        "E4": "The Longformer-large model used 32GB V100 GPUs.",
        "E12": "A small model was trained for 150K steps on text8.",
    }

    filtered = _filter_experimental_context_observations(
        response,
        evidence,
    )

    assert filtered.observations == []
    assert "experimental_setup" in filtered.insufficient_evidence_dimensions


def test_experimental_context_filter_preserves_matching_model_scale():
    from researchpilot.research.ollama_provider import (
        _filter_experimental_context_observations,
    )

    response = _make_experiment_scope_response()
    evidence = {
        "E4": "The Longformer-large model used global attention.",
        "E12": "The Longformer-large model was evaluated.",
    }

    filtered = _filter_experimental_context_observations(
        response,
        evidence,
    )

    assert len(filtered.observations) == 1
    assert filtered.insufficient_evidence_dimensions == []


def test_final_retry_rejects_additional_template_placeholders():
    placeholders = [
        "[DatasetA]",
        "[DatasetB]",
        "[task1]",
        "[task2]",
        "[task]",
        "[BLEU-1]",
        "[small dataset size]",
        "[model complexity]",
    ]

    for placeholder in placeholders:
        payload = {
            "observations": [
                _observation(
                    "dataset",
                    f"The paper uses {placeholder}.",
                )
            ],
            "insufficient_evidence_dimensions": [],
        }

        result = _extract_with_retry_payload(payload)

        assert result.response.observations == [], placeholder
        assert "dataset" in result.response.insufficient_evidence_dimensions
        assert len(result.extraction_rejections) == 1
        assert "Placeholder text" in result.extraction_rejections[0].reason


def test_final_retry_preserves_legitimate_bracketed_scientific_tokens():
    from researchpilot.research.ollama_provider import (
        _contains_placeholder_observation,
    )

    tokens = ["[CLS]", "[MASK]", "[SEP]", "[PAD]", "[1]"]

    for token in tokens:
        payload = {
            "observations": [
                _observation(
                    "methodology",
                    f"The method uses token {token}.",
                )
            ],
            "insufficient_evidence_dimensions": [],
        }

        assert not _contains_placeholder_observation(payload), token


def test_assemble_comparison_preserves_extraction_rejections():
    rejection_a = ExtractionRejection(
        document_id="paper-a",
        dimension="dataset",
        observation="The paper uses an unsupported dataset.",
        evidence_ids=["E1"],
        reason="The observation was rejected as a placeholder.",
    )
    rejection_b = ExtractionRejection(
        document_id="paper-b",
        dimension="results",
        observation="The paper reports an unsupported result.",
        evidence_ids=["E2"],
        reason="The observation was rejected as a placeholder.",
    )

    paper_responses = {
        "paper-a": PaperExtractionResult(
            response=make_draft(),
            numeric_rejections=[],
            extraction_rejections=[rejection_a],
        ),
        "paper-b": PaperExtractionResult(
            response=make_draft(),
            numeric_rejections=[],
            extraction_rejections=[rejection_b],
        ),
    }

    comparison = OllamaPaperComparisonProvider._assemble_comparison(
        document_ids=["paper-a", "paper-b"],
        paper_responses=paper_responses,
    )

    assert comparison.extraction_rejections == [
        rejection_a,
        rejection_b,
    ]
    assert [
        rejection.document_id
        for rejection in comparison.extraction_rejections
    ] == ["paper-a", "paper-b"]

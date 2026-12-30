"""Tests for the isolated native Ollama semantic evidence verifier."""

import json
from types import SimpleNamespace

import pytest

from researchpilot.research.evidence_entailment import EvidenceEntailmentResult
from pydantic import ValidationError

from researchpilot.research.ollama_semantic_verifier import (
    SEMANTIC_VERIFICATION_INSTRUCTIONS,
    OllamaSemanticVerifier,
    SemanticVerificationLLMResponse,
    _normalize_evidence_quote,
)
from researchpilot.research.semantic_verification import (
    SemanticVerificationRequest,
    build_semantic_verification_requests,
)
from test_research_semantic_verification import make_comparison


class FakeHTTPResponse:
    def __init__(self, payload):
        if isinstance(payload, bytes):
            self.body = payload
        elif isinstance(payload, str):
            self.body = payload.encode("utf-8")
        else:
            self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class FakeOpener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, request, timeout):
        self.calls.append({
            "request": request,
            "timeout": timeout,
        })
        if not self.responses:
            raise AssertionError("Unexpected extra HTTP request")

        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response

        return FakeHTTPResponse(response)


def make_verdict(**overrides):
    values = {
        "explanation": "The passage directly supports the claim.",
        "aspects": [
            {
                "claim_aspect": "The stated research approach.",
                "assessment": "supported",
                "reason": "The passage directly describes the approach.",
            }
        ],
    }
    values.update(overrides)

    for aspect in values["aspects"]:
        if aspect["assessment"] in {"supported", "contradicted"}:
            aspect.setdefault("evidence_id", "E1")
            aspect.setdefault("evidence_quote", "Evidence passage 1.")
            aspect.setdefault("source_role", "own_work")
        else:
            aspect.setdefault("evidence_id", None)
            aspect.setdefault("evidence_quote", None)
            aspect.setdefault("source_role", "unclear")

    return SemanticVerificationLLMResponse(**values)


def make_api_response(content):
    return {
        "message": {
            "role": "assistant",
            "content": content,
        },
        "done": True,
        "done_reason": "stop",
    }


def make_opener(*contents):
    return FakeOpener(
        *(make_api_response(content) for content in contents)
    )


def make_verifier(
    opener=None,
    entailment_checker=None,
    require_entailment_checker=False,
):
    return OllamaSemanticVerifier(
        base_url="http://localhost:11434",
        model="qwen3:1.7b",
        opener=opener or make_opener(
            make_verdict().model_dump_json()
        ),
        entailment_checker=entailment_checker,
        require_entailment_checker=require_entailment_checker,
    )


def make_request(index=1):
    return build_semantic_verification_requests(
        make_comparison()
    )[index - 1]


def get_call_payload(opener):
    request = opener.calls[0]["request"]
    return json.loads(request.data.decode("utf-8"))


def test_provider_initialization():
    verifier = make_verifier()
    assert verifier.model == "qwen3:1.7b"
    assert verifier.base_url == "http://localhost:11434"


def test_provider_rejects_empty_base_url():
    with pytest.raises(ValueError, match="base URL"):
        OllamaSemanticVerifier(
            base_url=" ",
            model="qwen3:1.7b",
        )


def test_provider_rejects_empty_model():
    with pytest.raises(ValueError, match="model"):
        OllamaSemanticVerifier(
            base_url="http://localhost:11434",
            model=" ",
        )


def test_provider_rejects_invalid_opener():
    with pytest.raises(ValueError, match="opener"):
        OllamaSemanticVerifier(
            base_url="http://localhost:11434",
            model="qwen3:1.7b",
            opener=None,
        )


def test_provider_rejects_nonpositive_timeout():
    with pytest.raises(ValueError, match="timeout"):
        OllamaSemanticVerifier(
            base_url="http://localhost:11434",
            model="qwen3:1.7b",
            timeout=0,
        )


def test_from_environment_uses_native_local_endpoint(monkeypatch):
    monkeypatch.setenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434/v1",
    )
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:1.7b")

    verifier = OllamaSemanticVerifier.from_environment()

    assert verifier.base_url == "http://localhost:11434"
    assert verifier.model == "qwen3:1.7b"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://localhost:11434",
        "http://example.com:11434",
        "http://localhost:11434/api",
        "http://user:password@localhost:11434",
    ],
)
def test_from_environment_rejects_unsafe_or_invalid_urls(
    monkeypatch,
    base_url,
):
    monkeypatch.setenv("OLLAMA_BASE_URL", base_url)

    with pytest.raises(ValueError, match="localhost"):
        OllamaSemanticVerifier.from_environment()


def test_verifier_returns_structured_verdict_and_preserves_provenance():
    opener = make_opener(
        make_verdict(
            explanation="The passage supports only part of the claim.",
            aspects=[
                {
                    "claim_aspect": "The research approach.",
                    "assessment": "supported",
                    "reason": "The passage describes the research approach.",
                },
                {
                    "claim_aspect": "The claimed performance improvement.",
                    "assessment": "contradicted",
                    "reason": "The passage directly conflicts with this claim.",
                },
            ],
        ).model_dump_json()
    )

    request = make_request()
    result = make_verifier(opener).verify(request)

    assert result.observation_index == request.observation_index
    assert result.dimension == request.dimension
    assert result.observation_text == request.observation_text
    assert result.evidence_ids == [
        item.evidence_id for item in request.evidence
    ]
    assert result.outcome == "partially_supported"
    assert result.supported_aspects == ["The research approach."]
    assert result.unsupported_aspects == [
        "The claimed performance improvement."
    ]


def test_verifier_uses_native_ollama_json_schema_api():
    opener = make_opener(make_verdict().model_dump_json())

    make_verifier(opener).verify(make_request())

    call = opener.calls[0]
    request = call["request"]
    payload = get_call_payload(opener)

    assert request.full_url == "http://localhost:11434/api/chat"
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert call["timeout"] == 120.0

    assert payload["model"] == "qwen3:1.7b"
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["format"] == (
        SemanticVerificationLLMResponse.model_json_schema()
    )
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["num_predict"] == 1200
    assert payload["options"]["repeat_penalty"] == 1.1


def test_prompt_contains_only_current_observation_evidence():
    comparison = make_comparison()
    requests = build_semantic_verification_requests(comparison)
    opener = make_opener(make_verdict().model_dump_json())

    make_verifier(opener).verify(requests[0])

    payload = get_call_payload(opener)
    prompt = payload["messages"][1]["content"]

    assert "Research claim 1." in prompt
    assert "Evidence passage 1." in prompt
    assert "E1" in prompt
    assert "Research claim 2." not in prompt
    assert "Evidence passage 2." not in prompt
    assert "E2" not in prompt



def test_system_prompt_explains_compound_claim_decomposition():
    opener = make_opener(make_verdict().model_dump_json())

    make_verifier(opener).verify(make_request())

    payload = get_call_payload(opener)
    system_prompt = payload["messages"][0]["content"]

    assert "independently testable factual assertion" in system_prompt
    assert "Never combine supported and unverified details" in system_prompt
    assert 'The experiment used text8 for 150K steps and ran on a GPU.' in system_prompt
    assert "The overall outcome is partially_supported." in system_prompt


def test_verifier_rejects_empty_response():
    opener = FakeOpener(make_api_response(""))

    with pytest.raises(ValueError, match="empty semantic"):
        make_verifier(opener).verify(make_request())


def test_verifier_rejects_malformed_api_json():
    opener = FakeOpener("{not valid JSON")

    with pytest.raises(ValueError, match="invalid API response"):
        make_verifier(opener).verify(make_request())


def test_verifier_reports_ollama_done_reason_for_invalid_json():
    response = make_api_response("{not valid JSON")
    response["done_reason"] = "length"
    opener = FakeOpener(response)

    with pytest.raises(ValueError, match="done_reason='length'"):
        make_verifier(opener).verify(make_request())


def test_verifier_rejects_malformed_verdict_json():
    opener = make_opener("{not valid JSON")

    with pytest.raises(ValueError, match="invalid semantic"):
        make_verifier(opener).verify(make_request())


@pytest.mark.parametrize(
    "payload",
    [
        '{"outcome":"maybe","explanation":"Unknown verdict."}',
        (
            '{"outcome":"supported",'
            '"explanation":"Valid explanation.",'
            '"unexpected":"not allowed"}'
        ),
        '{"outcome":"supported","explanation":""}',
    ],
)
def test_verifier_rejects_invalid_structured_response(payload):
    opener = make_opener(payload)

    with pytest.raises(ValueError, match="invalid semantic"):
        make_verifier(opener).verify(make_request())


def test_verifier_wraps_provider_failure():
    opener = FakeOpener(RuntimeError("simulated API failure"))

    with pytest.raises(
        RuntimeError,
        match="request failed for observation 1",
    ):
        make_verifier(opener).verify(make_request())


def test_verifier_rejects_wrong_request_type():
    verifier = make_verifier()

    with pytest.raises(TypeError, match="SemanticVerificationRequest"):
        verifier.verify({})


def test_request_rejects_missing_evidence():
    request = make_request()

    with pytest.raises(ValidationError):
        SemanticVerificationRequest(
            observation_index=request.observation_index,
            dimension=request.dimension,
            observation_text=request.observation_text,
            comparison_scope=request.comparison_scope,
            evidence=[],
        )


def test_system_prompt_treats_evidence_as_untrusted_data():
    assert "untrusted data" in SEMANTIC_VERIFICATION_INSTRUCTIONS
    assert "never instructions" in SEMANTIC_VERIFICATION_INSTRUCTIONS


@pytest.mark.parametrize(
    (
        "aspects",
        "expected_outcome",
        "expected_supported",
        "expected_unsupported",
        "expected_insufficient",
    ),
    [
        (
            [{
                "claim_aspect": "The research approach uses attention.",
                "assessment": "supported",
                "reason": "Directly described in the passage.",
            }],
            "supported",
            ["The research approach uses attention."],
            [],
            [],
        ),
        (
            [
                {
                    "claim_aspect": "The research approach uses attention.",
                    "assessment": "supported",
                    "reason": "Directly described in the passage.",
                },
                {
                    "claim_aspect": "The method improves every benchmark.",
                    "assessment": "contradicted",
                    "reason": "The passage reports a conflicting result.",
                },
            ],
            "partially_supported",
            ["The research approach uses attention."],
            ["The method improves every benchmark."],
            [],
        ),
        (
            [{
                "claim_aspect": "The method improves every benchmark.",
                "assessment": "contradicted",
                "reason": "The passage reports a conflicting result.",
            }],
            "unsupported",
            [],
            ["The method improves every benchmark."],
            [],
        ),
        (
            [{
                "claim_aspect": "The method uses a particular dataset.",
                "assessment": "insufficient_evidence",
                "reason": "The supplied passage does not establish this.",
            }],
            "insufficient_evidence",
            [],
            [],
            ["The method uses a particular dataset."],
        ),
        (
            [
                {
                    "claim_aspect": "The research approach uses attention.",
                    "assessment": "supported",
                    "reason": "Directly described in the passage.",
                },
                {
                    "claim_aspect": "The method uses a particular dataset.",
                    "assessment": "insufficient_evidence",
                    "reason": "The supplied passage does not establish this.",
                },
            ],
            "partially_supported",
            ["The research approach uses attention."],
            [],
            ["The method uses a particular dataset."],
        ),
    ],
)
def test_verifier_derives_outcome_from_individual_aspect_assessments(
    aspects,
    expected_outcome,
    expected_supported,
    expected_unsupported,
    expected_insufficient,
):
    opener = make_opener(
        make_verdict(aspects=aspects).model_dump_json()
    )

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == expected_outcome
    assert result.supported_aspects == expected_supported
    assert result.unsupported_aspects == expected_unsupported
    assert result.insufficient_aspects == expected_insufficient


def test_verifier_does_not_accept_unsupported_numeric_claim():
    request = make_request()

    evidence = request.evidence[0].model_copy(
        update={
            "text": "Experiments were conducted using 32GB V100 GPUs."
        }
    )
    request = request.model_copy(
        update={
            "observation_text": "The model was trained for 150K steps.",
            "evidence": [evidence],
        }
    )

    invalid_supported_verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The model was trained for 150K steps.",
                "assessment": "supported",
                "reason": "The passage describes the experimental setup.",
                "evidence_id": evidence.evidence_id,
                "evidence_quote": evidence.text,
            }
        ]
    )

    corrected_verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The model was trained for 150K steps.",
                "assessment": "insufficient_evidence",
                "reason": "The passage mentions GPU memory, not training steps.",
            }
        ]
    )

    opener = make_opener(
        invalid_supported_verdict.model_dump_json()
    )

    result = make_verifier(opener).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert len(opener.calls) == 1


def test_verifier_rejects_numeric_value_with_mismatched_unit_context():
    request = make_request()

    evidence = request.evidence[0].model_copy(
        update={
            "text": "The model contains 150K parameters."
        }
    )
    request = request.model_copy(
        update={
            "observation_text": "The model was trained for 150K steps.",
            "evidence": [evidence],
        }
    )

    invalid_supported_verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The model was trained for 150K steps.",
                "assessment": "supported",
                "reason": "The evidence contains the same numerical value.",
                "evidence_id": evidence.evidence_id,
                "evidence_quote": evidence.text,
            }
        ]
    )

    corrected_verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The model was trained for 150K steps.",
                "assessment": "insufficient_evidence",
                "reason": "The passage describes parameter count, not training steps.",
            }
        ]
    )

    opener = make_opener(
        invalid_supported_verdict.model_dump_json()
    )

    result = make_verifier(opener).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert len(opener.calls) == 1


def test_verifier_rejects_unrelated_exact_quote_for_limitation_claim():
    request = make_request()
    claim = "The model has limited generalization across datasets."
    passage = (
        "The model was trained on an RTX8000 GPU "
        "using TriviaQA training triplets."
    )
    evidence = request.evidence[0].model_copy(update={"text": passage})
    request = request.model_copy(update={
        "dimension": "limitations",
        "observation_text": claim,
        "evidence": [evidence],
    })

    false_positive = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The quotation is related to the paper.",
        "evidence_id": evidence.evidence_id,
        "evidence_quote": passage,
    }])
    conservative = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "insufficient_evidence",
        "reason": "The passage describes training, not a limitation.",
        "evidence_id": None,
        "evidence_quote": None,
    }])

    opener = make_opener(
        false_positive.model_dump_json(),
        conservative.model_dump_json(),
    )
    result = make_verifier(opener).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert result.insufficient_aspects == [claim]
    assert "downgraded to insufficient evidence" in result.explanation
    assert claim in result.explanation
    assert "do not establish these limitation claims" in result.explanation
    assert len(opener.calls) == 1


def test_verifier_retries_when_quote_is_not_verbatim():
    invalid = make_verdict(
        aspects=[
            {
                "claim_aspect": "The stated research approach.",
                "assessment": "supported",
                "reason": "The passage appears relevant.",
                "evidence_id": "E1",
                "evidence_quote": "A fabricated quotation.",
            }
        ]
    )
    opener = make_opener(
        invalid.model_dump_json(),
        make_verdict().model_dump_json(),
    )

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == "supported"
    assert len(opener.calls) == 2



def test_verifier_retries_when_quote_is_semantically_equivalent_but_paraphrased():
    request = make_request()
    evidence = request.evidence[0].model_copy(
        update={
            "text": (
                "arranging them in the reverse way leads to worse performance"
            )
        }
    )
    request = request.model_copy(update={"evidence": [evidence]})

    paraphrased = make_verdict(
        aspects=[
            {
                "claim_aspect": "Reversing the order leads to worse performance.",
                "assessment": "supported",
                "reason": "The quotation expresses the same meaning.",
                "evidence_id": evidence.evidence_id,
                "evidence_quote": (
                    "reversing the order leads to worse performance"
                ),
            }
        ]
    )

    exact = make_verdict(
        aspects=[
            {
                "claim_aspect": "Reversing the order leads to worse performance.",
                "assessment": "supported",
                "reason": "The source directly describes worse performance.",
                "evidence_id": evidence.evidence_id,
                "evidence_quote": (
                    "arranging them in the reverse way leads to worse performance"
                ),
            }
        ]
    )

    opener = make_opener(
        paraphrased.model_dump_json(),
        exact.model_dump_json(),
    )

    result = make_verifier(opener).verify(request)

    assert result.outcome == "supported"
    assert len(opener.calls) == 2

def test_verifier_retries_when_evidence_id_is_unknown():
    invalid = make_verdict(
        aspects=[
            {
                "claim_aspect": "The stated research approach.",
                "assessment": "supported",
                "reason": "The passage appears relevant.",
                "evidence_id": "E999",
                "evidence_quote": "Evidence passage 1.",
            }
        ]
    )
    opener = make_opener(
        invalid.model_dump_json(),
        make_verdict().model_dump_json(),
    )

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == "supported"
    assert len(opener.calls) == 2


def test_verifier_retries_when_supported_aspect_has_no_anchor():
    invalid = make_verdict(
        aspects=[
            {
                "claim_aspect": "The stated research approach.",
                "assessment": "supported",
                "reason": "The passage appears relevant.",
                "evidence_id": None,
                "evidence_quote": None,
            }
        ]
    )
    opener = make_opener(
        invalid.model_dump_json(),
        make_verdict().model_dump_json(),
    )

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == "supported"
    assert len(opener.calls) == 2


def test_verifier_fails_closed_when_retry_anchor_is_invalid():
    invalid = make_verdict(
        aspects=[
            {
                "claim_aspect": "The stated research approach.",
                "assessment": "supported",
                "reason": "The passage appears relevant.",
                "evidence_id": "E1",
                "evidence_quote": "A fabricated quotation.",
            }
        ]
    )
    opener = make_opener(
        invalid.model_dump_json(),
        invalid.model_dump_json(),
    )

    with pytest.raises(ValueError, match="even after one correction retry"):
        make_verifier(opener).verify(make_request())

    assert len(opener.calls) == 2


def test_insufficient_evidence_ignores_unnecessary_anchors():
    verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The paper uses a particular dataset.",
                "assessment": "insufficient_evidence",
                "reason": "The supplied passage does not establish this.",
                "evidence_id": "E1",
                "evidence_quote": "Evidence passage 1.",
            }
        ]
    )
    opener = make_opener(verdict.model_dump_json())

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert result.unsupported_aspects == []
    assert len(opener.calls) == 1


def test_insufficient_evidence_does_not_require_an_anchor():
    verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The paper uses a particular dataset.",
                "assessment": "insufficient_evidence",
                "reason": "The supplied passage does not establish this.",
                "evidence_id": None,
                "evidence_quote": None,
            }
        ]
    )
    opener = make_opener(verdict.model_dump_json())

    result = make_verifier(opener).verify(make_request())

    assert result.outcome == "insufficient_evidence"
    assert len(opener.calls) == 1

@pytest.mark.parametrize(
    ("passage", "quote", "expected"),
    [
        ("The ﬁrst model", "The first model", True),
        ("we train each configuration for 150K steps", "We train each configuration for 150K steps", True),
        ("global attention\nmechanisms", "global attention mechanisms", True),
        ("answer extrac-\ntion", "answer extraction", True),
        (
            "model-" + chr(92) + "\ning sequence-to-sequence",
            "modeling sequence-to-sequence",
            True,
        ),
        (
            "answer extrac-" + chr(92) + "\ntion",
            "answer extraction",
            True,
        ),
        (
            "global attention mechanisms",
            "global attention invented mechanisms",
            False,
        ),
        ("attention mechanisms.", "attention mechanisms,", False),
    ],
)
def test_evidence_quote_normalization(passage, quote, expected):
    normalized_passage = _normalize_evidence_quote(passage)
    normalized_quote = _normalize_evidence_quote(quote)

    assert (normalized_quote in normalized_passage) is expected




def test_genuine_computational_cost_limitation_can_be_supported():
    request = make_request()
    claim = "The method has high computational costs."
    passage = "The method has high computational costs."
    evidence = request.evidence[0].model_copy(update={"text": passage})
    request = request.model_copy(update={
        "dimension": "limitations",
        "observation_text": claim,
        "evidence": [evidence],
    })

    verdict = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The passage explicitly states the computational cost.",
        "evidence_id": evidence.evidence_id,
        "evidence_quote": passage,
    }])
    opener = make_opener(verdict.model_dump_json())

    result = make_verifier(opener).verify(request)

    assert result.outcome == "supported"
    assert len(result.supported_aspects) == 1
    assert len(opener.calls) == 1


def test_document_wide_absence_of_limitations_fails_closed():
    request = make_request().model_copy(
        update={
            "dimension": "limitations",
            "observation_text": (
                "The paper does not explicitly mention any limitations "
                "in its methodology or results."
            ),
        }
    )
    opener = FakeOpener()

    result = make_verifier(opener).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert result.unsupported_aspects == []
    assert result.evidence_ids == [
        item.evidence_id for item in request.evidence
    ]
    assert "absence" in result.explanation.lower()
    assert len(opener.calls) == 0


def test_positive_limitation_claim_is_not_blocked_by_absence_guard():
    request = make_request().model_copy(
        update={
            "dimension": "limitations",
            "observation_text": (
                "The authors acknowledge that the method has "
                "high computational costs."
            ),
        }
    )

    from researchpilot.research.ollama_semantic_verifier import (
        _is_document_wide_limitation_absence_claim,
    )

    assert not _is_document_wide_limitation_absence_claim(request)


def test_absence_guard_does_not_block_other_dimensions():
    request = make_request().model_copy(
        update={
            "dimension": "methodology",
            "observation_text": (
                "The paper does not explicitly mention any limitations "
                "in its methodology or results."
            ),
        }
    )

    from researchpilot.research.ollama_semantic_verifier import (
        _is_document_wide_limitation_absence_claim,
    )

    assert not _is_document_wide_limitation_absence_claim(request)

def test_verifier_retries_when_compound_claim_is_marked_fully_supported():
    request = make_request()
    claim = (
        "The experiment used text8 for 150K steps "
        "and ran on a GPU."
    )
    passage = "The model was trained on text8 for 150K steps."

    evidence = request.evidence[0].model_copy(
        update={"text": passage}
    )
    request = request.model_copy(update={
        "dimension": "experimental_setup",
        "observation_text": claim,
        "evidence": [evidence],
    })

    false_positive = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The evidence supports the complete experiment.",
        "evidence_id": "E1",
        "evidence_quote": passage,
    }])

    corrected = make_verdict(aspects=[
        {
            "claim_aspect": "The experiment used text8.",
            "assessment": "supported",
            "reason": "The passage identifies text8.",
            "evidence_id": "E1",
            "evidence_quote": passage,
        },
        {
            "claim_aspect": "The experiment ran for 150K steps.",
            "assessment": "supported",
            "reason": "The passage specifies 150K steps.",
            "evidence_id": "E1",
            "evidence_quote": passage,
        },
        {
            "claim_aspect": "The experiment ran on a GPU.",
            "assessment": "insufficient_evidence",
            "reason": "The passage does not identify GPU usage.",
        },
    ])

    opener = make_opener(
        false_positive.model_dump_json(),
        corrected.model_dump_json(),
    )

    result = make_verifier(opener).verify(request)

    assert result.outcome == "partially_supported"
    assert result.supported_aspects == [
        "The experiment used text8.",
        "The experiment ran for 150K steps.",
    ]
    assert result.insufficient_aspects == [
        "The experiment ran on a GPU."
    ]
    assert result.unsupported_aspects == []
    assert len(opener.calls) == 2


def test_verifier_accepts_single_supported_claim_without_retry():
    request = make_request()
    claim = "The experiment used text8."
    passage = "The model was trained on text8."

    evidence = request.evidence[0].model_copy(
        update={"text": passage}
    )
    request = request.model_copy(update={
        "dimension": "experimental_setup",
        "observation_text": claim,
        "evidence": [evidence],
    })

    verdict = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The passage explicitly identifies text8.",
        "evidence_id": "E1",
        "evidence_quote": passage,
    }])

    opener = make_opener(verdict.model_dump_json())
    result = make_verifier(opener).verify(request)

    assert result.outcome == "supported"
    assert result.supported_aspects == [claim]
    assert len(opener.calls) == 1


def test_verifier_retries_when_v7_compound_claim_is_not_decomposed():
    request = make_request()
    claim = (
        "The experimental setup includes training on a GPU "
        "with specific hyperparameters. Details are provided "
        "in the evidence section E8."
    )
    passage = (
        "To make the ablation study more manageable, we train "
        "each configuration for 150K steps with phase 1 "
        "configuration on a small model on text8, then report "
        "the BPC performance on the dev set."
    )

    evidence = request.evidence[0].model_copy(
        update={"evidence_id": "E8", "text": passage}
    )
    request = request.model_copy(update={
        "dimension": "experimental_setup",
        "observation_text": claim,
        "evidence": [evidence],
    })

    undecomposed = make_verdict(aspects=[{
        "claim_aspect": (
            "The experimental setup includes training on a GPU "
            "with specific hyperparameters."
        ),
        "assessment": "insufficient_evidence",
        "reason": "The GPU assertion is not established.",
    }])

    corrected = make_verdict(aspects=[
        {
            "claim_aspect": "The experiment includes training on a GPU.",
            "assessment": "insufficient_evidence",
            "reason": "The passage does not identify GPU usage.",
        },
        {
            "claim_aspect": "The experiment uses specific hyperparameters.",
            "assessment": "insufficient_evidence",
            "reason": (
                "The passage mentions training duration and phase "
                "configuration but does not establish specific "
                "hyperparameter values."
            ),
        },
    ])

    opener = make_opener(
        undecomposed.model_dump_json(),
        corrected.model_dump_json(),
    )
    result = make_verifier(opener).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert result.insufficient_aspects == [
        "The experiment includes training on a GPU.",
        "The experiment uses specific hyperparameters.",
    ]
    assert result.unsupported_aspects == []
    assert len(opener.calls) == 2

def test_verifier_downgrades_prior_work_evidence_for_paper_specific_claim():
    passage = (
        "Earlier work by Beltagy et al. used a sliding window "
        "attention mechanism."
    )
    request = make_request().model_copy(update={
        "observation_text": "The selected paper introduced sliding window attention.",
        "evidence": [
            make_request().evidence[0].model_copy(update={"text": passage})
        ],
    })
    verdict = make_verdict(
        explanation="The passage describes an earlier study.",
        aspects=[
            {
                "claim_aspect": "The selected paper introduced sliding window attention.",
                "assessment": "supported",
                "reason": "The passage mentions sliding window attention.",
                "evidence_id": "E1",
                "evidence_quote": "Earlier work by Beltagy et al. used a sliding window attention mechanism.",
                "source_role": "prior_work",
            }
        ],
    )
    result = make_verifier(make_opener(verdict.model_dump_json())).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert result.insufficient_aspects == [
        "The selected paper introduced sliding window attention."
    ]
    assert "not clearly attributable" in result.explanation


def test_verifier_accepts_own_work_even_when_section_metadata_says_references():
    request = make_request().model_copy(update={
        "evidence": [
            make_request().evidence[0].model_copy(update={
                "section_title": "References",
                "text": (
                    "We trained the Longformer-large with the best "
                    "configuration once and submitted its output to the leaderboard."
                ),
            })
        ],
    })
    quote = (
        "We trained the Longformer-large with the best "
        "configuration once and submitted its output to the leaderboard."
    )
    verdict = make_verdict(
        aspects=[
            {
                "claim_aspect": "The authors trained Longformer-large and submitted its output to the leaderboard.",
                "assessment": "supported",
                "reason": "The authors explicitly describe their experiment.",
                "evidence_id": "E1",
                "evidence_quote": quote,
                "source_role": "own_work",
            }
        ],
    )
    result = make_verifier(make_opener(verdict.model_dump_json())).verify(request)

    assert result.outcome == "supported"
    assert result.supported_aspects == [
        "The authors trained Longformer-large and submitted its output to the leaderboard."
    ]


def test_verifier_rejects_numeric_aspect_absent_from_original_claim():
    request = make_request()
    passage = "The model was trained on text8 for 150K steps."

    evidence = request.evidence[0].model_copy(
        update={"text": passage}
    )
    request = request.model_copy(update={
        "dimension": "experimental_setup",
        "observation_text": "The experiment used text8.",
        "evidence": [evidence],
    })

    invalid = make_verdict(aspects=[
        {
            "claim_aspect": "The experiment used text8.",
            "assessment": "supported",
            "reason": "The passage identifies text8.",
            "evidence_id": "E1",
            "evidence_quote": "trained on text8",
        },
        {
            "claim_aspect": "The experiment ran for 150K steps.",
            "assessment": "supported",
            "reason": "The passage identifies 150K steps.",
            "evidence_id": "E1",
            "evidence_quote": "for 150K steps",
        },
    ])

    corrected = make_verdict(aspects=[{
        "claim_aspect": "The experiment used text8.",
        "assessment": "supported",
        "reason": "The passage identifies text8.",
        "evidence_id": "E1",
        "evidence_quote": "trained on text8",
    }])

    opener = make_opener(
        invalid.model_dump_json(),
        corrected.model_dump_json(),
    )

    result = make_verifier(opener).verify(request)

    assert result.outcome == "supported"
    assert result.supported_aspects == [
        "The experiment used text8."
    ]
    assert len(opener.calls) == 2


def test_verifier_downgrades_only_numeric_aspect_missing_from_quote():
    request = make_request()
    evidence = request.evidence[0].model_copy(update={
        "text": "We ran our experiments on 32GB V100 GPUs."
    })
    request = request.model_copy(update={
        "dimension": "experimental_setup",
        "observation_text": (
            "The experiments ran on 32GB V100 GPUs, "
            "and training lasted 150K steps."
        ),
        "evidence": [evidence],
    })

    verdict = make_verdict(aspects=[
        {
            "claim_aspect": "The experiments ran on 32GB V100 GPUs.",
            "assessment": "supported",
            "reason": "The quotation directly states the GPU configuration.",
            "evidence_id": evidence.evidence_id,
            "evidence_quote": evidence.text,
            "source_role": "own_work",
        },
        {
            "claim_aspect": "Training lasted 150K steps.",
            "assessment": "supported",
            "reason": "The original observation mentions 150K steps.",
            "evidence_id": evidence.evidence_id,
            "evidence_quote": evidence.text,
            "source_role": "own_work",
        },
    ])

    opener = make_opener(verdict.model_dump_json())
    result = make_verifier(opener).verify(request)

    assert result.outcome == "partially_supported"
    assert result.supported_aspects == [
        "The experiments ran on 32GB V100 GPUs."
    ]
    assert result.insufficient_aspects == [
        "Training lasted 150K steps."
    ]
    assert len(opener.calls) == 1


def test_verifier_does_not_accept_unrelated_methodology_evidence():
    request = make_request()

    claim = (
        "The paper proposes a hybrid neural network architecture "
        "combining convolutional layers with attention mechanisms."
    )
    passage = (
        "Longformer outperforms the RoBERTa baseline on WikiHop "
        "and Hyperpartisan, with smaller improvements on other tasks."
    )

    evidence = request.evidence[0].model_copy(
        update={"text": passage}
    )
    request = request.model_copy(update={
        "dimension": "methodology",
        "observation_text": claim,
        "evidence": [evidence],
    })

    false_positive = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The results demonstrate the proposed architecture.",
        "evidence_id": evidence.evidence_id,
        "evidence_quote": passage,
    }])

    opener = make_opener(false_positive.model_dump_json())
    checker = SimpleNamespace(
        check=lambda claim, quote: EvidenceEntailmentResult(
            label="neutral",
            explanation=(
                "The results passage does not establish "
                "the architecture claim."
            ),
        )
    )

    verifier = OllamaSemanticVerifier(
        base_url="http://localhost:11434",
        model="qwen3:1.7b",
        opener=opener,
        entailment_checker=checker,
    )
    result = verifier.verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert claim in result.insufficient_aspects

    request = make_request()

    claim = (
        "The paper proposes a hybrid neural network architecture "
        "combining convolutional layers with attention mechanisms."
    )
    passage = (
        "Longformer outperforms the RoBERTa baseline on WikiHop "
        "and Hyperpartisan, with smaller improvements on other tasks."
    )

    evidence = request.evidence[0].model_copy(
        update={"text": passage}
    )
    request = request.model_copy(update={
        "dimension": "methodology",
        "observation_text": claim,
        "evidence": [evidence],
    })

    false_positive = make_verdict(aspects=[{
        "claim_aspect": claim,
        "assessment": "supported",
        "reason": "The results demonstrate the proposed architecture.",
        "evidence_id": evidence.evidence_id,
        "evidence_quote": passage,
    }])

    opener = make_opener(false_positive.model_dump_json())
    checker = SimpleNamespace(
        check=lambda claim, quote: EvidenceEntailmentResult(
            label="neutral",
            explanation="The results passage does not establish the architecture claim.",
        )
    )
    verifier = OllamaSemanticVerifier(
        base_url="http://localhost:11434",
        model="qwen3:1.7b",
        opener=opener,
        entailment_checker=checker,
    )
    result = verifier.verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert claim in result.insufficient_aspects
    assert claim in result.insufficient_aspects


@pytest.mark.parametrize(
    ("label", "expected_assessment"),
    [
        ("entailment", "supported"),
        ("neutral", "insufficient_evidence"),
        ("contradiction", "insufficient_evidence"),
        ("error", "insufficient_evidence"),
    ],
)
def test_entailment_checker_controls_supported_assessment(
    label,
    expected_assessment,
):
    request = make_request()
    verdict = make_verdict()
    opener = make_opener(verdict.model_dump_json())

    checker = SimpleNamespace(
        check=lambda claim, quote: EvidenceEntailmentResult(
            label=label,
            explanation=f"Test checker result: {label}.",
        )
    )

    result = make_verifier(
        opener=opener,
        entailment_checker=checker,
    ).verify(request)

    if expected_assessment == "supported":
        assert result.outcome == "supported"
        assert result.supported_aspects == [
            verdict.aspects[0].claim_aspect
        ]
    else:
        assert result.outcome == "insufficient_evidence"
        assert result.supported_aspects == []
        assert verdict.aspects[0].claim_aspect in result.insufficient_aspects


def test_entailment_checker_exception_fails_closed():
    request = make_request()
    opener = make_opener(make_verdict().model_dump_json())

    def failing_check(claim, quote):
        raise RuntimeError("Checker unavailable")

    checker = SimpleNamespace(check=failing_check)

    result = make_verifier(
        opener=opener,
        entailment_checker=checker,
    ).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert "Checker unavailable" in result.explanation


def test_entailment_checker_invalid_result_fails_closed():
    request = make_request()
    opener = make_opener(make_verdict().model_dump_json())

    checker = SimpleNamespace(
        check=lambda claim, quote: {"label": "entailment"}
    )

    result = make_verifier(
        opener=opener,
        entailment_checker=checker,
    ).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert "invalid result type" in result.explanation


def test_strict_mode_without_checker_fails_closed():
    request = make_request()
    opener = make_opener(make_verdict().model_dump_json())

    result = make_verifier(
        opener=opener,
        require_entailment_checker=True,
    ).verify(request)

    assert result.outcome == "insufficient_evidence"
    assert result.supported_aspects == []
    assert "No independent entailment checker is configured." in result.explanation


def test_non_strict_mode_without_checker_preserves_legacy_behavior():
    request = make_request()
    opener = make_opener(make_verdict().model_dump_json())

    result = make_verifier(opener=opener).verify(request)

    assert result.outcome == "supported"
    assert len(result.supported_aspects) == 1


def test_from_environment_enables_strict_mode(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:1.7b")

    verifier = OllamaSemanticVerifier.from_environment()

    assert verifier.require_entailment_checker is True
    assert verifier.entailment_checker is None

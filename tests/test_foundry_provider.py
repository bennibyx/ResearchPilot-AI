from types import SimpleNamespace

import pytest

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.rag.foundry_provider import FoundryResearchAnswerProvider


class FakeResponses:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.output)


class FakeClient:
    def __init__(self, output):
        self.responses = FakeResponses(output)


def make_context(with_evidence=True):
    evidence = []

    if with_evidence:
        evidence = [
            EvidenceItem(
                evidence_id="E1",
                document_id="doc-1",
                chunk_id="chunk-1",
                document_name="attention_paper.pdf",
                page_number=1,
                section_title="Introduction",
                text="Attention enables contextual information exchange.",
                start_char=0,
                end_char=52,
            )
        ]

    return AssembledContext(
        question="How does attention work?",
        evidence=evidence,
        context_text=(
            "[E1]\nEvidence:\nAttention enables contextual information exchange."
            if with_evidence
            else ""
        ),
        excluded_chunk_ids=[],
        context_char_count=(
            len("[E1]\nEvidence:\nAttention enables contextual information exchange.")
            if with_evidence
            else 0
        ),
    )


def make_answer():
    return ResearchAnswer(
        question="How does attention work?",
        summary="Attention enables contextual information exchange.",
        claims=[
            AnswerClaim(
                statement="Attention enables contextual information exchange.",
                claim_type="reported_finding",
                citations=[EvidenceCitation(evidence_id="E1")],
            )
        ],
    )


def test_foundry_provider_returns_structured_answer():
    expected_answer = make_answer()
    client = FakeClient(expected_answer)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    result = provider.generate(make_context())

    assert result == expected_answer
    assert len(client.responses.calls) == 1

    call = client.responses.calls[0]
    assert call["model"] == "test-deployment"
    assert call["text_format"] is ResearchAnswer


def test_foundry_provider_does_not_call_model_without_evidence():
    client = FakeClient(None)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    result = provider.generate(make_context(with_evidence=False))

    assert result.insufficient_evidence is True
    assert result.claims == []
    assert client.responses.calls == []


def test_foundry_provider_rejects_missing_structured_output():
    client = FakeClient(None)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    with pytest.raises(ValueError, match="did not return"):
        provider.generate(make_context())


def test_foundry_provider_rejects_incorrect_response_type():
    client = FakeClient({"summary": "Not a ResearchAnswer"})

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    with pytest.raises(TypeError, match="ResearchAnswer"):
        provider.generate(make_context())


def test_foundry_provider_rejects_invalid_context():
    client = FakeClient(make_answer())

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    with pytest.raises(TypeError, match="AssembledContext"):
        provider.generate("not a context")


def test_foundry_provider_rejects_missing_environment_variables(monkeypatch):
    from researchpilot.rag.foundry_provider import FoundryResearchAnswerProvider

    monkeypatch.delenv("FOUNDRY_BASE_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_API_KEY", raising=False)
    monkeypatch.delenv("FOUNDRY_MODEL", raising=False)

    with pytest.raises(ValueError, match="FOUNDRY_BASE_URL"):
        FoundryResearchAnswerProvider.from_environment()


def test_foundry_provider_rejects_non_https_endpoint(monkeypatch):
    from researchpilot.rag.foundry_provider import FoundryResearchAnswerProvider

    monkeypatch.setenv("FOUNDRY_BASE_URL", "http://example.com")
    monkeypatch.setenv("FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-deployment")

    with pytest.raises(ValueError, match="HTTPS"):
        FoundryResearchAnswerProvider.from_environment()


def test_foundry_provider_builds_client_from_environment(monkeypatch):
    import researchpilot.rag.foundry_provider as foundry_module

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(foundry_module, "OpenAI", FakeOpenAI)
    monkeypatch.setenv(
        "FOUNDRY_BASE_URL",
        "https://example.services.ai.azure.com/",
    )
    monkeypatch.setenv("FOUNDRY_API_KEY", "test-secret")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-deployment")

    provider = foundry_module.FoundryResearchAnswerProvider.from_environment()

    assert captured["base_url"] == (
        "https://example.services.ai.azure.com/openai/v1/"
    )
    assert captured["api_key"] == "test-secret"
    assert provider.model == "test-deployment"


class FakeChatCompletions:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(parsed=self.output)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeChatClient:
    def __init__(self, output):
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeChatCompletions(output)
            )
        )


def test_foundry_provider_uses_responses_api_by_default():
    client = FakeClient(make_answer())

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    assert provider.api_mode == "responses"
    result = provider.generate(make_context())

    assert result == make_answer()
    assert len(client.responses.calls) == 1


def test_foundry_provider_uses_chat_completions_api():
    expected_answer = make_answer()
    client = FakeChatClient(expected_answer)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
        api_mode="chat_completions",
    )

    result = provider.generate(make_context())

    assert result == expected_answer

    calls = client.beta.chat.completions.calls
    assert len(calls) == 1
    assert calls[0]["model"] == "test-deployment"
    assert calls[0]["response_format"] is ResearchAnswer
    assert calls[0]["messages"][0]["role"] == "system"


def test_foundry_provider_rejects_missing_chat_structured_output():
    client = FakeChatClient(None)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
        api_mode="chat_completions",
    )

    with pytest.raises(ValueError, match="did not return"):
        provider.generate(make_context())


def test_foundry_provider_rejects_invalid_api_mode():
    with pytest.raises(ValueError, match="api_mode"):
        FoundryResearchAnswerProvider(
            client=FakeClient(make_answer()),
            model="test-deployment",
            api_mode="invalid",
        )


def test_foundry_provider_reads_api_mode_from_environment(monkeypatch):
    import researchpilot.rag.foundry_provider as foundry_module

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(foundry_module, "OpenAI", FakeOpenAI)
    monkeypatch.setenv(
        "FOUNDRY_BASE_URL",
        "https://example.services.ai.azure.com/",
    )
    monkeypatch.setenv("FOUNDRY_API_KEY", "test-secret")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-deployment")
    monkeypatch.setenv("FOUNDRY_API_MODE", "chat_completions")

    provider = foundry_module.FoundryResearchAnswerProvider.from_environment()

    assert provider.api_mode == "chat_completions"


def test_foundry_provider_defaults_environment_mode_to_responses(monkeypatch):
    import researchpilot.rag.foundry_provider as foundry_module

    class FakeOpenAI:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(foundry_module, "OpenAI", FakeOpenAI)
    monkeypatch.setenv(
        "FOUNDRY_BASE_URL",
        "https://example.services.ai.azure.com/",
    )
    monkeypatch.setenv("FOUNDRY_API_KEY", "test-secret")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-deployment")
    monkeypatch.delenv("FOUNDRY_API_MODE", raising=False)

    provider = foundry_module.FoundryResearchAnswerProvider.from_environment()

    assert provider.api_mode == "responses"


def test_foundry_provider_rejects_invalid_environment_mode(monkeypatch):
    import researchpilot.rag.foundry_provider as foundry_module

    monkeypatch.setenv(
        "FOUNDRY_BASE_URL",
        "https://example.services.ai.azure.com/",
    )
    monkeypatch.setenv("FOUNDRY_API_KEY", "test-secret")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-deployment")
    monkeypatch.setenv("FOUNDRY_API_MODE", "invalid")

    with pytest.raises(ValueError, match="FOUNDRY_API_MODE"):
        foundry_module.FoundryResearchAnswerProvider.from_environment()

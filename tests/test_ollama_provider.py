from types import SimpleNamespace

import pytest

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.rag.ollama_provider import OllamaResearchAnswerProvider


class FakeChatCompletions:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(parsed=self.output)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeClient:
    def __init__(self, output):
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeChatCompletions(output)
            )
        )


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
            "[E1]\nEvidence:\n"
            "Attention enables contextual information exchange."
            if with_evidence
            else ""
        ),
        excluded_chunk_ids=[],
        context_char_count=(
            len(
                "[E1]\nEvidence:\n"
                "Attention enables contextual information exchange."
            )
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
                statement=(
                    "Attention enables contextual information exchange."
                ),
                claim_type="reported_finding",
                citations=[
                    EvidenceCitation(evidence_id="E1")
                ],
            )
        ],
    )


def test_ollama_provider_returns_structured_answer():
    expected = make_answer()
    client = FakeClient(expected)

    provider = OllamaResearchAnswerProvider(
        client=client,
        model="qwen3:1.7b",
    )

    result = provider.generate(make_context())

    assert result == expected

    calls = client.beta.chat.completions.calls
    assert len(calls) == 1
    assert calls[0]["model"] == "qwen3:1.7b"
    assert calls[0]["response_format"] is ResearchAnswer
    assert calls[0]["messages"][0]["role"] == "system"


def test_ollama_provider_skips_model_without_evidence():
    client = FakeClient(None)

    provider = OllamaResearchAnswerProvider(
        client=client,
        model="qwen3:1.7b",
    )

    result = provider.generate(make_context(with_evidence=False))

    assert result.insufficient_evidence is True
    assert result.claims == []
    assert client.beta.chat.completions.calls == []


def test_ollama_provider_rejects_missing_structured_output():
    provider = OllamaResearchAnswerProvider(
        client=FakeClient(None),
        model="qwen3:1.7b",
    )

    with pytest.raises(ValueError, match="did not return"):
        provider.generate(make_context())


def test_ollama_provider_rejects_incorrect_response_type():
    provider = OllamaResearchAnswerProvider(
        client=FakeClient({"summary": "Invalid answer"}),
        model="qwen3:1.7b",
    )

    with pytest.raises(TypeError, match="ResearchAnswer"):
        provider.generate(make_context())


def test_ollama_provider_rejects_invalid_context():
    provider = OllamaResearchAnswerProvider(
        client=FakeClient(make_answer()),
        model="qwen3:1.7b",
    )

    with pytest.raises(TypeError, match="AssembledContext"):
        provider.generate("invalid context")


def test_ollama_provider_rejects_missing_client():
    with pytest.raises(ValueError, match="client"):
        OllamaResearchAnswerProvider(
            client=None,
            model="qwen3:1.7b",
        )


def test_ollama_provider_rejects_empty_model():
    with pytest.raises(ValueError, match="model"):
        OllamaResearchAnswerProvider(
            client=FakeClient(make_answer()),
            model=" ",
        )


def test_ollama_provider_uses_default_environment(monkeypatch):
    import researchpilot.rag.ollama_provider as module

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(module, "OpenAI", FakeOpenAI)

    provider = OllamaResearchAnswerProvider.from_environment()

    assert captured["base_url"] == "http://localhost:11434/v1/"
    assert captured["api_key"] == "ollama"
    assert provider.model == "qwen3:1.7b"


def test_ollama_provider_uses_custom_local_environment(monkeypatch):
    import researchpilot.rag.ollama_provider as module

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:1.7b")
    monkeypatch.setattr(module, "OpenAI", FakeOpenAI)

    provider = OllamaResearchAnswerProvider.from_environment()

    assert captured["base_url"] == "http://127.0.0.1:11434/v1/"
    assert provider.model == "qwen3:1.7b"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/v1",
        "http://192.168.1.10:11434/v1",
        "http://example.com/v1",
    ],
)
def test_ollama_provider_rejects_non_local_endpoint(monkeypatch, url):
    monkeypatch.setenv("OLLAMA_BASE_URL", url)

    with pytest.raises(ValueError, match="localhost"):
        OllamaResearchAnswerProvider.from_environment()


def test_ollama_provider_rejects_empty_model_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", " ")

    with pytest.raises(ValueError, match="OLLAMA_MODEL"):
        OllamaResearchAnswerProvider.from_environment()

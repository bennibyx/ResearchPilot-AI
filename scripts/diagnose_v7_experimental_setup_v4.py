from pathlib import Path
import json
from urllib.request import urlopen

from researchpilot.research.ollama_semantic_verifier import (
    OllamaSemanticVerifier,
)
from researchpilot.research.semantic_verification import (
    SemanticEvidence,
    SemanticVerificationRequest,
)

recorded_responses = []


def recording_opener(http_request, timeout):
    with urlopen(http_request, timeout=timeout) as response:
        body = response.read()
        recorded_responses.append(json.loads(body.decode("utf-8")))

    class RecordedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return body

    return RecordedResponse()


request = SemanticVerificationRequest(
    observation_index=1,
    dimension="experimental_setup",
    observation_text=(
        "The experimental setup includes training on a GPU "
        "with specific hyperparameters. Details are provided "
        "in the evidence section E8."
    ),
    comparison_scope="single_paper",
    evidence=[
        SemanticEvidence(
            evidence_id="E8",
            document_id=(
                "31c702cf3c1e14ff82e3b4a093812d26622ce067"
                "e4a8a61aa99d5cdb2c29d0d3"
            ),
            document_name="longformer.pdf",
            page_number=6,
            section_title="4.2.2 Ablation Study",
            chunk_id=(
                "31c702cf3c1e14ff82e3b4a093812d26622ce067"
                "e4a8a61aa99d5cdb2c29d0d3:page-6:chunk-1"
            ),
            text=(
                "4.2.2\n"
                "Ablation Study\n"
                "To show the importance of the design choices of "
                "our attention patterns, we tried different variants "
                "and report their controlled experiment results. "
                "To make the ablation study more manageable, we train "
                "each configuration for 150K steps4 with phase 1 "
                "configuration on a small model on text8, then "
                "report the BPC performance on the dev set.\n"
                "The top of Tab. 4 demonstrates the impact of "
                "different ways of configuring the window sizes "
                "per layer."
            ),
        )
    ],
)

output = Path(
    "data/evaluation/semantic_verifications/"
    "v7_experimental_setup_real_evidence_retry_prompt_update.json"
)

raw_output = output.with_name(
    "v7_experimental_setup_raw_responses_retry_prompt_update.json"
)
if raw_output.exists():
    raise FileExistsError(f"Refusing to overwrite: {raw_output}")

if output.exists():
    raise FileExistsError(f"Refusing to overwrite: {output}")

settings = OllamaSemanticVerifier.from_environment()
verifier = OllamaSemanticVerifier(
    base_url=settings.base_url,
    model=settings.model,
    opener=recording_opener,
    timeout=settings.timeout,
)

print(f"Model: {verifier.model}")
print("Testing original V7 experimental-setup claim...")
print("Using original E8 evidence from Longformer, page 6.")

verification_error = None
result = None
try:
    result = verifier.verify(request)
except Exception as exc:
    verification_error = f"{type(exc).__name__}: {exc}"

raw_report = {
    "verification_error": verification_error,
    "model": verifier.model,
    "call_count": len(recorded_responses),
    "responses": [],
}
for index, payload in enumerate(recorded_responses, start=1):
    message = payload.get("message", {})
    content = message.get("content", "") if isinstance(message, dict) else ""
    try:
        parsed = json.loads(content)
        aspect_count = len(parsed.get("aspects", []))
    except (json.JSONDecodeError, TypeError, AttributeError):
        aspect_count = None
    raw_report["responses"].append({
        "call": index,
        "done_reason": payload.get("done_reason"),
        "aspect_count": aspect_count,
        "raw_content": content,
    })

output.parent.mkdir(parents=True, exist_ok=True)
raw_output.write_text(
    json.dumps(raw_report, indent=2) + "\\n",
    encoding="utf-8",
)
if result is not None:
    output.write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nVerification result:")
    print(result.model_dump_json(indent=2))
    print(f"\nSaved: {output}")
else:
    print(f"\nVerification failed: {verification_error}")
print(f"Saved raw responses: {raw_output}")

from pathlib import Path

from researchpilot.research.ollama_semantic_verifier import (
    OllamaSemanticVerifier,
)
from researchpilot.research.semantic_verification import (
    SemanticEvidence,
    SemanticVerificationRequest,
)

claim = (
    "The experiment used text8 for 150K steps "
    "and ran on a GPU."
)

passage = "The model was trained on text8 for 150K steps."

request = SemanticVerificationRequest(
    observation_index=1,
    dimension="experimental_setup",
    observation_text=claim,
    comparison_scope="cross_paper",
    evidence=[
        SemanticEvidence(
            evidence_id="E1",
            document_id="synthetic-diagnostic-paper",
            document_name="Synthetic diagnostic evidence",
            page_number=1,
            section_title="Experimental setup",
            chunk_id="synthetic-diagnostic-chunk",
            text=passage,
        )
    ],
)

output = Path(
    "data/evaluation/semantic_verifications/"
    "compound_claim_qwen3_1_7b_diagnostic_v1.json"
)

if output.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing diagnostic: {output}"
    )

verifier = OllamaSemanticVerifier.from_environment()

print(f"Model: {verifier.model}")
print("Running real-model compound-claim diagnostic...")

result = verifier.verify(request)

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")

print("\nResult:")
print(result.model_dump_json(indent=2))
print(f"\nSaved diagnostic: {output}")

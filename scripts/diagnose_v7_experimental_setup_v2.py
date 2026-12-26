from pathlib import Path

from researchpilot.research.ollama_semantic_verifier import (
    OllamaSemanticVerifier,
)
from researchpilot.research.semantic_verification import (
    SemanticEvidence,
    SemanticVerificationRequest,
)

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
    "v7_experimental_setup_real_evidence_diagnostic_v2.json"
)

if output.exists():
    raise FileExistsError(f"Refusing to overwrite: {output}")

verifier = OllamaSemanticVerifier.from_environment()

print(f"Model: {verifier.model}")
print("Testing original V7 experimental-setup claim...")
print("Using original E8 evidence from Longformer, page 6.")

result = verifier.verify(request)

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    result.model_dump_json(indent=2) + "\n",
    encoding="utf-8",
)

print("\nVerification result:")
print(result.model_dump_json(indent=2))
print(f"\nSaved: {output}")

"""Run isolated semantic verification on an existing paper comparison."""

import argparse
import sys
from pathlib import Path

from researchpilot.research.evidence_review_io import load_comparison_report
from researchpilot.research.ollama_semantic_verifier import (
    OllamaSemanticVerifier,
)
from researchpilot.research.semantic_orchestrator import (
    verify_comparison_semantics,
)
from researchpilot.research.semantic_verification_io import (
    save_semantic_verification_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify comparison observations using local Ollama."
    )
    parser.add_argument("comparison", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/evaluation/semantic_verifications/"
            "attention_is_all_you_need_v3_v17_semantic_v1.json"
        ),
    )
    args = parser.parse_args()

    try:
        comparison = load_comparison_report(args.comparison)

        verifier = OllamaSemanticVerifier.from_environment()

        print(f"Provider: Ollama")
        print(f"Model: {verifier.model}")
        print(f"Observations to verify: {len(comparison.observations)}")
        print(f"Output: {args.output}")
        print("Starting isolated semantic verification...")

        report = verify_comparison_semantics(
            comparison,
            verifier,
            provider="ollama",
            model=verifier.model,
        )

        output_path = save_semantic_verification_report(
            args.output,
            report,
        )

        print("\nSemantic verification completed.")
        print(f"Verified observations: {len(report.verifications)}")
        print(f"Saved report: {output_path}")
        print("Original comparison report was not modified.")

        return 0

    except Exception as exc:
        import traceback

        print(
            f"Semantic verification failed: {exc}",
            file=sys.stderr,
        )
        print("\nFull exception chain:", file=sys.stderr)
        traceback.print_exception(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

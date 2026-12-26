"""Interactive human review of evidence in a saved paper comparison."""

import argparse
from pathlib import Path
from typing import Callable

from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    build_observation_evidence_review,
)
from researchpilot.research.evidence_review_io import (
    load_comparison_report,
    save_evidence_review_report,
)
from researchpilot.research.models import PaperComparison


OUTCOMES = {
    "s": "supported",
    "p": "partially_supported",
    "u": "unsupported",
    "i": "insufficient_evidence",
}


def collect_reviews(
    comparison: PaperComparison,
    source_report: str,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> EvidenceReviewReport:
    """Collect human evidence reviews through terminal prompts."""

    ask = input_fn or input
    show = output_fn or print
    reviews = []

    for index, observation in enumerate(
        comparison.observations, start=1
    ):
        show("\n" + "=" * 75)
        show(f"OBSERVATION {index} OF {len(comparison.observations)}")
        show("=" * 75)
        show(f"Dimension: {observation.dimension}")
        show(f"Type: {observation.observation_type}")
        show(f"Scope: {observation.comparison_scope}")
        show(f"\nClaim:\n{observation.observation}")

        if not observation.citations:
            show("\nNo citations are attached to this observation.")

        for citation in observation.citations:
            show("\n" + "-" * 75)
            show(
                f"Evidence {citation.evidence_id} | "
                f"Document: {citation.document_name}"
            )
            show(f"Page: {citation.page_number}")
            show(f"Section: {citation.section_title}")
            show(f"\nPassage:\n{citation.text}")

        show("\nReview decision:")
        show("  s = supported")
        show("  p = partially supported")
        show("  u = unsupported")
        show("  i = insufficient evidence")
        show("  k = skip this observation")
        show("  q = finish and save current reviews")

        while True:
            choice = ask("Your decision: ").strip().lower()

            if choice == "q":
                show("\nFinishing review early.")
                return EvidenceReviewReport(
                    source_report=source_report,
                    reviews=reviews,
                )

            if choice == "k":
                show("Observation skipped.")
                break

            if choice not in OUTCOMES:
                show("Invalid choice. Enter s, p, u, i, k, or q.")
                continue

            while True:
                explanation = ask(
                    "Explain your decision (required): "
                ).strip()

                if explanation:
                    break

                show("An explanation is required. Please try again.")

            review = build_observation_evidence_review(
                comparison=comparison,
                observation_index=index,
                outcome=OUTCOMES[choice],
                explanation=explanation,
            )

            reviews.append(review)
            show(f"Recorded review: {review.outcome}")
            break

    return EvidenceReviewReport(
        source_report=source_report,
        reviews=reviews,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review evidence supporting paper-comparison claims."
    )
    parser.add_argument(
        "report",
        type=Path,
        help="Path to the saved comparison JSON report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the human-review JSON file.",
    )
    args = parser.parse_args()

    try:
        comparison = load_comparison_report(args.report)

        output_path = args.output or (
            Path("data/evaluation/reviews")
            / f"{args.report.stem}_human_review.json"
        )

        print(f"Loaded comparison report: {args.report}")
        print(f"Observations to review: {len(comparison.observations)}")

        review_report = collect_reviews(
            comparison=comparison,
            source_report=str(args.report),
        )

        if not review_report.reviews:
            print("No reviews were recorded. No file was created.")
            return 0

        saved_path = save_evidence_review_report(
            output_path,
            review_report,
        )

        print(f"\nHuman review saved: {saved_path}")
        print(f"Reviews recorded: {len(review_report.reviews)}")
        print("Original comparison report was not modified.")

        return 0

    except FileExistsError as error:
        print(f"Refusing to overwrite an existing review: {error}")
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"Could not load comparison report: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

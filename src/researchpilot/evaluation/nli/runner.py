"""Experimental CrossEncoder evaluation runner for NLI benchmarks."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from researchpilot.evaluation.nli.benchmark import (
    NLIBenchmarkDataset,
)
from researchpilot.evaluation.nli.metrics import (
    NLI_LABELS,
    evaluate_nli_predictions,
)


DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_DATASET = Path(
    "data/evaluation/nli/researchpilot_nli_v1.json"
)
DEFAULT_BATCH_SIZE = 2


def resolve_device() -> str:
    """Select MPS when available, otherwise CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def normalize_label_mapping(
    id2label: dict[Any, str],
) -> dict[int, str]:
    """Validate and normalize the model's output label mapping."""
    mapping = {
        int(index): str(label).strip().lower()
        for index, label in id2label.items()
    }

    if set(mapping) != {0, 1, 2}:
        raise ValueError(
            f"Expected model output IDs 0, 1, 2; got {mapping}"
        )

    if set(mapping.values()) != set(NLI_LABELS):
        raise ValueError(
            f"Unexpected model labels: {mapping}. "
            f"Expected exactly {NLI_LABELS}."
        )

    return mapping


def predict_logits(
    model: Any,
    dataset: NLIBenchmarkDataset,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Run evidence-premise and claim-hypothesis inference."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    pairs = [
        (example.evidence, example.claim)
        for example in dataset.examples
    ]

    output = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        apply_softmax=False,
        convert_to_numpy=True,
    )

    logits = output.tolist()

    if len(logits) != len(dataset.examples):
        raise ValueError(
            "Model returned a different number of predictions "
            "than the benchmark contains."
        )

    validated_logits = []

    for row in logits:
        if len(row) != len(NLI_LABELS):
            raise ValueError(
                f"Expected 3 logits per example, got {len(row)}"
            )

        values = [float(value) for value in row]

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Model returned non-finite logits")

        validated_logits.append(values)

    return validated_logits


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Path:
    """Run NLI inference and save a non-overwriting JSON report."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {output_path}"
        )

    dataset = NLIBenchmarkDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )

    device = resolve_device()

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        model_name,
        device=device,
    )

    id2label = normalize_label_mapping(
        model.model.config.id2label
    )

    logits = predict_logits(
        model,
        dataset,
        batch_size=batch_size,
    )

    predicted_labels = [
        id2label[max(range(len(row)), key=row.__getitem__)]
        for row in logits
    ]

    expected_labels = [
        example.expected_label
        for example in dataset.examples
    ]

    metrics = evaluate_nli_predictions(
        expected=expected_labels,
        predicted=predicted_labels,
    )

    evaluated_at = datetime.now(timezone.utc).isoformat()

    report = {
        "experiment_id": (
            f"{dataset.dataset_id}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}"
        ),
        "evaluated_at_utc": evaluated_at,
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version,
        "model_name": model_name,
        "model_revision": getattr(
            model.model.config,
            "_commit_hash",
            None,
        ),
        "device": device,
        "batch_size": batch_size,
        "input_order": {
            "first": "evidence/premise",
            "second": "claim/hypothesis",
        },
        "logit_label_mapping": {
            str(index): label
            for index, label in id2label.items()
        },
        "score_type": "raw_logits",
        "probabilities_calibrated": False,
        "predictions": [
            {
                "example_id": example.example_id,
                "expected_label": example.expected_label,
                "predicted_label": prediction,
                "raw_logits": row,
                "category": example.category,
                "source_reference": example.source_reference,
            }
            for example, prediction, row in zip(
                dataset.examples,
                predicted_labels,
                logits,
            )
        ],
        "metrics": metrics.model_dump(mode="json"),
        "metric_note": (
            "A zero false-acceptance or false-rejection rate can "
            "represent an undefined rate when its denominator is zero."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize before opening the destination file.
    serialized_report = json.dumps(report, indent=2) + "\n"

    # Exclusive creation protects existing experiment reports.
    with output_path.open("x", encoding="utf-8") as file:
        file.write(serialized_report)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run experimental ResearchPilot NLI evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    args = parser.parse_args()

    result = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        model_name=args.model,
        batch_size=args.batch_size,
    )

    print(f"Evaluation report saved: {result}")


if __name__ == "__main__":
    main()
